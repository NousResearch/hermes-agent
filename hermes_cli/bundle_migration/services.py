"""Platform service discovery (systemd, launchd, Windows Task Scheduler / Startup)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import plistlib
import re
import shlex
import subprocess
import sys
from xml.parsers.expat import ExpatError

from hermes_cli.bundle_migration._paths import (
    _argv_references_source,
    _is_bundle_path_text,
    _norm_path_key,
    _profile_homes,
    _text_references_source,
)
from hermes_cli.bundle_migration.launchers import (
    _extract_source_root_from_argv,
    _extract_source_root_from_text,
)
from hermes_cli.bundle_migration.models import SourceServiceRef
from hermes_cli.gateway_systemd_unit_text import unit_text_values

_WIN_SET_ENV_RE = re.compile(
    r"""^\s*(?:set\s+)?"?HERMES_HOME\s*=\s*([^"\r\n]+)"?\s*$""",
    re.IGNORECASE | re.MULTILINE,
)
_WIN_VBS_ENV_RE = re.compile(
    r"""HERMES_HOME["']?\s*\)\s*=\s*"((?:""|[^"\r\n])+)" """,
    re.IGNORECASE | re.VERBOSE,
)
_WIN_VBS_TARGET_RE = re.compile(
    r"""^\s*target\s*=\s*"((?:""|[^"\r\n])+)"\s*$""",
    re.IGNORECASE | re.MULTILINE,
)
_WIN_QUOTED_LAUNCHER_RE = re.compile(r'"([^"]+\.(?:launcher\.json|vbs|cmd))"', re.IGNORECASE)
_WIN_BARE_UNC_SLASH_RE = re.compile(r"^//[^/\s]+/[^/\r\n]+/")
_WIN_LAUNCHER_PATH_RE = re.compile(r'"([^"]+\.(?:launcher\.json|vbs|cmd))"|(\S+\.(?:launcher\.json|vbs|cmd))', re.IGNORECASE)
_WIN_LAUNCHER_EXTS = (".launcher.json", ".cmd", ".vbs")


def _profile_from_service_name(name: str, prefixes: tuple[str, ...]) -> str:
    stem = name
    for ext in (".launcher.json", ".service", ".plist", ".lnk", ".vbs", ".cmd"):
        stem = stem.removesuffix(ext)
    for prefix in prefixes:
        if stem == prefix:
            return "default"
        if stem.startswith(f"{prefix}-") or stem.startswith(f"{prefix}_"):
            return stem[len(prefix) + 1 :] or "default"
    return "default"


def _resolve_service_profile(
    service_home: Path | None,
    hermes_home: Path,
    service_name: str,
    prefixes: tuple[str, ...],
) -> str:
    """Resolve the Hermes profile from *service_home* rather than a custom-root hash suffix."""
    homes = _profile_homes(hermes_home)
    if service_home is not None:
        svc_key = _norm_path_key(service_home)
        for profile, home in homes:
            if _norm_path_key(home) == svc_key:
                return profile
        return "default"
    candidate = _profile_from_service_name(service_name, prefixes)
    valid_profiles = {profile for profile, _ in homes}
    return candidate if candidate in valid_profiles else "default"


def _allowed_home_keys(hermes_home: Path) -> set[str]:
    keys = {_norm_path_key(hermes_home)}
    for _, home in _profile_homes(hermes_home):
        keys.add(_norm_path_key(home))
    return keys


def _service_account_home(platform: str) -> Path:
    """Resolve the OS account home matching ``user_systemd_unit_dir`` / ``get_launchd_plist_path``."""
    from hermes_constants import get_real_home

    if platform == "darwin":
        try:
            import pwd

            return Path(pwd.getpwuid(os.getuid()).pw_dir)  # windows-footgun: ok — macOS-only launchd path
        except (ImportError, KeyError, OSError, AttributeError):
            pass
    return Path(get_real_home())


def _native_default_home(platform: str | None = None) -> Path:
    """Platform-native default Hermes home matching ``hermes_constants.account_default_hermes_home``."""
    plat = platform or sys.platform
    suffix = os.environ.get("HERMES_DATA_DIR_SUFFIX", "")
    if plat == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        if local_appdata:
            return Path(local_appdata) / ("hermes" + suffix)
        userprofile = os.environ.get("USERPROFILE", "").strip()
        base = Path(userprofile) if userprofile else _service_account_home("win32")
        return base / "AppData" / "Local" / ("hermes" + suffix)
    return _service_account_home(plat) / (".hermes" + suffix)


def _windows_startup_dir() -> Path | None:
    """Resolve the Windows Startup folder matching ``gateway_windows._startup_dir``."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    userprofile = os.environ.get("USERPROFILE", "").strip() or os.environ.get("HOME", "").strip()
    if userprofile:
        return (
            Path(userprofile)
            / "AppData"
            / "Roaming"
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs"
            / "Startup"
        )
    return None


def _read_windows_script_text(path: Path) -> str:
    """Read a Windows ``.launcher.json``, ``.lnk``, ``.vbs``, or ``.cmd`` launcher as text."""
    raw = path.read_bytes()
    if path.suffix.lower() == ".lnk":
        from hermes_cli.gateway_migrate_backends_windows import lnk_command

        cmd = lnk_command(raw)
        if cmd is None:
            raise UnicodeDecodeError("lnk", raw, 0, len(raw), "unreadable shell link")
        return " ".join(f'"{part}"' for part in cmd)
    if path.name.lower().endswith(".launcher.json"):
        import json

        text = raw.decode("utf-8-sig")
        try:
            data = json.loads(text)
        except ValueError:
            return text
        if isinstance(data, dict):
            lines: list[str] = []
            for key in ("hermes_home", "working_dir", "requires"):
                val = data.get(key)
                if isinstance(val, str):
                    lines.append(f"HERMES_HOME={val}" if key == "hermes_home" else val)
            env = data.get("env")
            if isinstance(env, dict):
                lines.extend(f"{k}={v}" for k, v in env.items() if isinstance(k, str) and isinstance(v, str))
            for key in ("pythonpath", "argv"):
                vals = data.get(key)
                if isinstance(vals, list):
                    lines.extend(v for v in vals if isinstance(v, str))
            return "\n".join(lines)
        return text
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def _service_belongs_to_home(service_home: Path | None, hermes_home: Path, *, platform: str | None = None) -> bool:
    """True only when a service targets *hermes_home* (or one of its live profiles)."""
    allowed = _allowed_home_keys(hermes_home)
    if service_home is not None:
        return _norm_path_key(service_home) in allowed
    # When a service omits HERMES_HOME, the OS launches it against the account's native default root.
    return _norm_path_key(_native_default_home(platform)) in allowed


def _target_service_suffix(expected_home: Path, profile: str, *, platform: str) -> str:
    if profile and profile != "default":
        return profile
    if _norm_path_key(expected_home) == _norm_path_key(_native_default_home(platform)):
        return ""
    try:
        resolved = expected_home.resolve()
    except OSError:
        resolved = expected_home
    return hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]


def _check_pinned_owner(
    service_path: Path,
    pinned: Path | None,
    expected_key: str,
    *,
    platform: str,
) -> tuple[Path, Path] | None:
    if pinned is not None:
        return (service_path, pinned) if _norm_path_key(pinned) != expected_key else None
    native_default = _native_default_home(platform)
    return (service_path, native_default) if _norm_path_key(native_default) != expected_key else None


def _parse_windows_startup_target(text: str) -> str | None:
    match = _WIN_VBS_TARGET_RE.search(text)
    if match:
        return match.group(1).replace('""', '"').strip() or None
    quoted = _WIN_QUOTED_LAUNCHER_RE.search(text)
    if quoted:
        return quoted.group(1).strip() or None
    return None


def _home_from_gateway_service_path(raw_launcher: str) -> Path | None:
    """Infer the owning ``HERMES_HOME`` from ``<home>/gateway-service/<launcher>.{vbs,cmd}``."""
    if "\\" in raw_launcher or re.match(r"^[A-Za-z]:[/\\]", raw_launcher):
        win_p = PureWindowsPath(raw_launcher)
        if win_p.parent.name.lower() == "gateway-service" and str(win_p.parent.parent):
            return Path(str(win_p.parent.parent))
        return None
    p = Path(raw_launcher)
    if p.parent.name.lower() == "gateway-service":
        return p.parent.parent
    return None


def _owner_from_windows_launcher_ref(raw_launcher: str) -> Path | None:
    candidate = Path(raw_launcher)
    if candidate.is_file():
        try:
            text = _read_windows_script_text(candidate)
            pinned = _parse_windows_script_hermes_home(text)
            if pinned is not None:
                return pinned
        except (OSError, UnicodeError):
            pass
    return _home_from_gateway_service_path(raw_launcher)


def _owner_from_windows_script(text: str) -> Path | None:
    pinned = _parse_windows_script_hermes_home(text)
    if pinned is not None:
        return pinned
    chained = _parse_windows_startup_target(text)
    if chained:
        return _owner_from_windows_launcher_ref(chained)
    return None


_WIN_TASK_ABSENT_HINTS = (
    "cannot find the file",
    "cannot find the path",
    "does not exist",
)


def _system_tool(name: str) -> str | None:
    """``executable=`` for *name*: its System32 copy, or None (run it by name) on a partly updated
    install without the resolver."""
    try:
        from hermes_platform.resolver.windows_system import system_tool
    except ImportError:
        return None
    return system_tool(name)


def _windows_task_absent_via_csv(task_name: str) -> bool | None:
    """Locale-independently check whether *task_name* is absent from ``schtasks /Query /FO CSV /NH``."""
    from hermes_cli.gateway_windows import _decode_schtasks_output

    try:
        proc = subprocess.run(
            ["schtasks.exe", "/Query", "/FO", "CSV", "/NH"], executable=_system_tool("schtasks"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    listing = _decode_schtasks_output(proc.stdout or b"")
    needle = f'"\\{task_name}"'.casefold()
    for line in listing.splitlines():
        if line.lstrip().casefold().startswith(needle):
            return False
    return True


def _query_windows_task_xml(task_name: str) -> tuple[str | None, bool]:
    """Return ``(xml_text, unreadable)`` for *task_name* from ``schtasks.exe /Query /XML``."""
    from hermes_cli.gateway_windows import _decode_schtasks_output

    try:
        proc = subprocess.run(
            ["schtasks.exe", "/Query", "/TN", task_name, "/XML"], executable=_system_tool("schtasks"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10.0,
            check=False,
        )
    except FileNotFoundError:
        return None, False
    except (OSError, subprocess.SubprocessError):
        return None, True
    text = _decode_schtasks_output(proc.stdout or b"")
    if proc.returncode == 0 and text.strip():
        return text, False
    absent = _windows_task_absent_via_csv(task_name)
    if absent is True:
        return None, False
    if absent is False:
        return None, True
    err_text = _decode_schtasks_output(proc.stderr or b"")
    combined = f"{err_text}\n{text}".lower()
    if any(hint in combined for hint in _WIN_TASK_ABSENT_HINTS):
        return None, False
    return None, True


def _launcher_ref_from_task_xml(xml_text: str) -> str | None:
    """Extract the target ``.vbs`` or ``.cmd`` launcher path from a Scheduled Task XML export."""
    try:
        from defusedxml import ElementTree as SafeET
        from defusedxml.common import DefusedXmlException
    except ImportError:
        return None
    try:
        root = SafeET.fromstring(xml_text)
    except (SafeET.ParseError, DefusedXmlException, ValueError):
        return None
    commands: list[str] = []
    arguments: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        val = (elem.text or "").strip()
        if not val:
            continue
        if tag == "Command":
            commands.append(val)
        elif tag == "Arguments":
            arguments.append(val)
    # Direct `.cmd`/`.vbs`/`.launcher.json` Exec/Command is a single path (may contain unquoted spaces).
    for cmd in commands:
        cleaned = cmd.strip().strip('"')
        if cleaned.lower().endswith(_WIN_LAUNCHER_EXTS):
            return cleaned
    for arg in arguments:
        # Extract quoted launcher paths first so flags like `-I "C:\...\launcher.py" "C:\...\Hermes_Gateway.launcher.json"`
        # or `//B //Nologo "C:\...\Hermes_Gateway.vbs"` are never mistaken for a bare path starting with `/`.
        quoted = _WIN_QUOTED_LAUNCHER_RE.search(arg)
        if quoted:
            return quoted.group(1).strip() or None
        cleaned = arg.strip().strip('"')
        if (
            '"' not in cleaned
            and cleaned.lower().endswith(_WIN_LAUNCHER_EXTS)
            and (
                re.match(r"^[A-Za-z]:[/\\]", cleaned)
                or cleaned.startswith("\\\\")
                or bool(_WIN_BARE_UNC_SLASH_RE.match(cleaned))
                or (cleaned.startswith("/") and not cleaned.startswith("//"))
            )
        ):
            return cleaned
        match = _WIN_LAUNCHER_PATH_RE.search(arg)
        if match:
            return (match.group(1) or match.group(2) or "").strip() or None
    return None


def check_windows_task_ownership(task_name: str, expected_home: Path) -> tuple[Path, Path] | None:
    """Return ``(task_ref, foreign_home)`` if Scheduled Task *task_name* exists and does not belong to *expected_home*."""
    xml_text, unreadable = _query_windows_task_xml(task_name)
    if unreadable:
        return (Path(f"schtasks:{task_name}"), Path("<unreadable>"))
    if not xml_text:
        return None
    launcher_ref = _launcher_ref_from_task_xml(xml_text)
    task_owner = _owner_from_windows_launcher_ref(launcher_ref) if launcher_ref else None
    if task_owner is None:
        return (Path(f"schtasks:{task_name}"), Path("<unknown-owner>"))
    if _norm_path_key(task_owner) != _norm_path_key(expected_home):
        return (Path(f"schtasks:{task_name}"), task_owner)
    return None


def _find_foreign_systemd_service(
    suffix: str,
    *,
    system: bool,
    expected_key: str,
) -> tuple[Path, Path] | None:
    if system:
        unit_dir = Path("/etc/systemd/system")
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        unit_dir = (Path(xdg) if xdg else _service_account_home("linux") / ".config") / "systemd" / "user"
    unit_path = unit_dir / (f"hermes-gateway-{suffix}.service" if suffix else "hermes-gateway.service")
    if not (unit_path.exists() or unit_path.is_symlink()):
        return None
    try:
        pinned = _parse_systemd_hermes_home(unit_path.read_text(encoding="utf-8-sig"))
    except OSError:
        return (unit_path, Path("<unreadable>"))
    return _check_pinned_owner(unit_path, pinned, expected_key, platform="linux")


def _find_foreign_launchd_service(suffix: str, *, expected_key: str) -> tuple[Path, Path] | None:
    plist_path = (
        _service_account_home("darwin")
        / "Library"
        / "LaunchAgents"
        / (f"ai.hermes.gateway-{suffix}.plist" if suffix else "ai.hermes.gateway.plist")
    )
    if not (plist_path.exists() or plist_path.is_symlink()):
        return None
    try:
        with plist_path.open("rb") as fh:
            data = plistlib.load(fh)
    except (OSError, ValueError, plistlib.InvalidFileException, ExpatError):
        return (plist_path, Path("<unreadable>"))
    pinned = _parse_launchd_hermes_home(data) if isinstance(data, dict) else None
    return _check_pinned_owner(plist_path, pinned, expected_key, platform="darwin")


def _find_foreign_windows_service(
    suffix: str,
    *,
    expected_home: Path,
    expected_key: str,
) -> tuple[Path, Path] | None:
    task_name = f"Hermes_Gateway_{suffix}" if suffix else "Hermes_Gateway"
    task_conflict = check_windows_task_ownership(task_name, expected_home)
    if task_conflict is not None:
        return task_conflict

    candidates: list[Path] = [
        expected_home / "gateway-service" / f"{task_name}.launcher.json",
        expected_home / "gateway-service" / f"{task_name}.vbs",
        expected_home / "gateway-service" / f"{task_name}.cmd",
    ]
    startup = _windows_startup_dir()
    if startup is not None:
        candidates.extend((startup / f"{task_name}.lnk", startup / f"{task_name}.vbs", startup / f"{task_name}.cmd"))
    for script_path in candidates:
        if not (script_path.exists() or script_path.is_symlink()):
            continue
        try:
            text = _read_windows_script_text(script_path)
        except (OSError, UnicodeError):
            return (script_path, Path("<unreadable>"))
        pinned = _owner_from_windows_script(text)
        owner_conflict = _check_pinned_owner(script_path, pinned, expected_key, platform="win32")
        if owner_conflict is not None:
            return owner_conflict
    return None


def find_foreign_target_service(
    profile: str,
    *,
    system: bool,
    home: Path,
    platform: str,
) -> tuple[Path, Path] | None:
    """Return ``(service_path, foreign_home)`` if the target gateway unit/plist/task belongs to another home."""
    expected_home = home if (not profile or profile == "default") else (home / "profiles" / profile)
    expected_key = _norm_path_key(expected_home)
    suffix = _target_service_suffix(expected_home, profile, platform=platform)

    if platform == "linux":
        return _find_foreign_systemd_service(suffix, system=system, expected_key=expected_key)
    if platform == "darwin":
        return _find_foreign_launchd_service(suffix, expected_key=expected_key)
    if platform == "win32":
        return _find_foreign_windows_service(suffix, expected_home=expected_home, expected_key=expected_key)
    return None


def _parse_systemd_hermes_home(unit_text: str) -> Path | None:
    """Extract ``HERMES_HOME`` (or ``$HOME/.hermes``) declared in a systemd unit file."""
    found_home: str | None = None
    for raw_line in unit_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if not line.startswith("Environment="):
            continue
        rhs = line[len("Environment=") :].strip()
        try:
            assignments = shlex.split(rhs)
        except ValueError:
            assignments = [rhs.strip("\"'")]
        for item in assignments:
            if "=" not in item:
                continue
            key, val = item.split("=", 1)
            val = val.strip().replace("%%", "%")  # a unit file doubles a literal percent sign
            if key == "HERMES_HOME" and val:
                return Path(os.path.expanduser(val))
            if key == "HOME" and val and found_home is None:
                found_home = val
    if found_home:
        return Path(os.path.expanduser(found_home)) / ".hermes"
    return None


def _parse_launchd_hermes_home(data: dict) -> Path | None:
    env_vars = data.get("EnvironmentVariables")
    if not isinstance(env_vars, dict):
        return None
    raw_hh = env_vars.get("HERMES_HOME")
    if isinstance(raw_hh, str) and raw_hh.strip():
        return Path(os.path.expanduser(raw_hh.strip()))
    raw_home = env_vars.get("HOME")
    if isinstance(raw_home, str) and raw_home.strip():
        return Path(os.path.expanduser(raw_home.strip())) / ".hermes"
    return None


def _parse_windows_script_hermes_home(text: str, default_home: Path | None = None) -> Path | None:
    stripped = text.lstrip()
    if stripped.startswith("{"):
        import json

        try:
            data = json.loads(stripped)
        except ValueError:
            data = None
        if isinstance(data, dict):
            raw = data.get("hermes_home")
            if not isinstance(raw, str) and isinstance(data.get("env"), dict):
                raw = data["env"].get("HERMES_HOME")
            if isinstance(raw, str) and raw.strip():
                return Path(os.path.expandvars(raw.strip()))
    for pattern in (_WIN_SET_ENV_RE, _WIN_VBS_ENV_RE):
        match = pattern.search(text)
        if match and match.group(1).strip():
            raw = match.group(1).replace('""', '"').strip()
            return Path(os.path.expandvars(raw))
    return default_home


def _dangling_source_root_from_text(text: str, hermes_home: Path) -> Path | None:
    if not text or _is_bundle_path_text(text):
        return None
    extracted = _extract_source_root_from_text(text, hermes_home)
    if extracted is not None:
        return extracted if not extracted.is_dir() else None
    default_root = hermes_home / "hermes-agent"
    if not default_root.exists() and _text_references_source(text, default_root, hermes_home):
        return default_root
    return None


def _systemd_unit_references_source(text: str, source_root: Path, hermes_home: Path) -> bool:
    return not _is_bundle_path_text(text) and _argv_references_source(
        unit_text_values(text), source_root, hermes_home, platform="linux")


def _dangling_source_root_from_systemd_unit(text: str, hermes_home: Path) -> Path | None:
    if _is_bundle_path_text(text):
        return None
    values = unit_text_values(text)
    root = _dangling_source_root_from_argv(values, hermes_home, platform="linux")
    if root is None and _extract_source_root_from_argv(values, hermes_home) is None:
        return _dangling_source_root_from_text(text, hermes_home)  # a path that is not absolute (``%h/...``)
    return root


def _is_dangling_source_text(text: str, hermes_home: Path) -> bool:
    return _dangling_source_root_from_text(text, hermes_home) is not None


def discover_source_services_with_foreign(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> tuple[list[SourceServiceRef], bool]:
    """Return ``(owned_services, has_foreign_home_services)`` for *source_root*."""
    plat = platform or sys.platform
    if plat == "linux":
        return _discover_systemd_services(hermes_home, source_root=source_root)
    if plat == "darwin":
        return _discover_launchd_services(hermes_home, source_root=source_root)
    if plat == "win32":
        return _discover_windows_services(hermes_home, source_root=source_root)
    return [], False


def discover_source_services(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> list[SourceServiceRef]:
    """List installed gateway/dashboard services belonging to *hermes_home* that execute from *source_root*."""
    owned, _ = discover_source_services_with_foreign(source_root, hermes_home, platform=platform)
    return owned


def discover_dangling_source_services(
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> list[SourceServiceRef]:
    """List services belonging to *hermes_home* that still point at a removed source checkout."""
    plat = platform or sys.platform
    if plat == "linux":
        owned, _ = _discover_systemd_services(hermes_home, source_root=None)
        return owned
    if plat == "darwin":
        owned, _ = _discover_launchd_services(hermes_home, source_root=None)
        return owned
    if plat == "win32":
        owned, _ = _discover_windows_services(hermes_home, source_root=None)
        return owned
    return []


def _discover_systemd_services(
    hermes_home: Path,
    *,
    source_root: Path | None,
) -> tuple[list[SourceServiceRef], bool]:
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    user_dir = Path(xdg_cfg) / "systemd" / "user" if xdg_cfg else Path.home() / ".config" / "systemd" / "user"
    roots = (("systemd_user", user_dir), ("systemd_system", Path("/etc/systemd/system")))
    found: list[SourceServiceRef] = []
    has_foreign = False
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
            dangling_root: Path | None = None
            if source_root is not None:
                matches = _systemd_unit_references_source(text, source_root, hermes_home)
            else:
                dangling_root = _dangling_source_root_from_systemd_unit(text, hermes_home)
                matches = dangling_root is not None
            if not matches:
                continue
            service_home = _parse_systemd_hermes_home(text)
            if not _service_belongs_to_home(service_home, hermes_home):
                has_foreign = True
                continue
            profile = _resolve_service_profile(service_home, hermes_home, unit_path.name, ("hermes-gateway",))
            found.append(
                SourceServiceRef(
                    kind=kind,  # type: ignore[arg-type]
                    profile=profile,
                    identifier=unit_path.stem,
                    path=str(unit_path),
                    hermes_home=str(service_home) if service_home is not None else None,
                    source_root=str(dangling_root) if dangling_root is not None else None,
                )
            )
    return found, has_foreign


_JXA_SYSTEM_RE = re.compile(r"\$\.system\(\s*(?=\")")
_APPLESCRIPT_SHELL_RE = re.compile(r"\bdo\s+shell\s+script\s+(?=\")", re.IGNORECASE)
_SHELL_REDIRECT_TOKENS = {">", ">>", "<", "1>", "1>>", "2>", "2>>", "&>", "&>>"}


def _split_shell_command_argv(shell_cmd: str) -> list[str]:
    try:
        tokens = shlex.split(shell_cmd)
    except ValueError:
        tokens = shell_cmd.split()
    if tokens and tokens[0] == "exec":
        tokens = tokens[1:]
    argv: list[str] = []
    for tok in tokens:
        if tok in _SHELL_REDIRECT_TOKENS or tok.startswith((">", "1>", "2>", "&>")):
            break
        argv.append(tok)
    return argv


def _extract_embedded_shell_from_script(script: str) -> str | None:
    decoder = json.JSONDecoder()
    for pattern in (_JXA_SYSTEM_RE, _APPLESCRIPT_SHELL_RE):
        match = pattern.search(script)
        if not match:
            continue
        try:
            decoded, _ = decoder.raw_decode(script, match.end())
        except ValueError:
            continue
        if isinstance(decoded, str) and decoded.strip():
            return decoded
    return None


_RAW_SHELL_TOKEN_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"|(\S+)")


def _expand_shell_c_command(cmd_str: str, pos_args: list[str]) -> list[str]:
    """Parse ``sh -c <cmd> <$0> <$1> ...`` preserving quote semantics before unquoting.

    Only exact double-quoted forwarding forms (``"$@"`` and ``"$1"``, ``"$2"``, ...) expand
    into positional arguments; single-quoted literals (``'$1'``) stay literal and ``"$*"``
    joins into a single string per POSIX rather than splitting into separate argv elements.
    """
    if not pos_args:
        return _split_shell_command_argv(cmd_str)
    argv: list[str] = []
    for match in _RAW_SHELL_TOKEN_RE.finditer(cmd_str):
        single, double, bare = match.groups()
        if bare is not None:
            if not argv and bare == "exec":
                continue
            if bare in _SHELL_REDIRECT_TOKENS or bare.startswith((">", "1>", "2>", "&>")):
                break
            argv.append(bare)
        elif single is not None:
            argv.append(single)
        elif double is not None:
            if double == "$@":
                argv.extend(pos_args)
            elif double == "$*":
                argv.append(" ".join(pos_args))
            elif re.fullmatch(r"\$[1-9]\d*", double):
                pos_idx = int(double[1:]) - 1
                if 0 <= pos_idx < len(pos_args):
                    argv.append(pos_args[pos_idx])
            else:
                argv.append(double)
    return argv


def _extract_launchd_command(raw_args: list[str]) -> tuple[list[str], str]:
    """Unwrap macOS launchd ``ProgramArguments`` (including ``osascript`` JXA and ``sh -c`` wrappers).

    Returns ``(argv, command_text)`` preserving exact argv token boundaries for paths with spaces.
    """
    args = [str(a) for a in raw_args if a is not None]
    if not args:
        return [], ""
    exe_name = Path(args[0]).name
    if exe_name == "osascript":
        for idx, arg in enumerate(args[:-1]):
            if arg != "-e":
                continue
            embedded = _extract_embedded_shell_from_script(args[idx + 1])
            if embedded:
                return _split_shell_command_argv(embedded), embedded
    elif exe_name in {"sh", "bash", "zsh"}:
        for idx, arg in enumerate(args[:-1]):
            if arg == "-c" and args[idx + 1].strip():
                cmd_str = args[idx + 1]
                # POSIX `sh -c <cmd> <$0> <$1> ...`: positional args start after $0.
                pos_args = args[idx + 3 :]
                expanded = _expand_shell_c_command(cmd_str, pos_args)
                return expanded, (shlex.join(expanded) if pos_args else cmd_str)
    return args, shlex.join(args)


def _dangling_source_root_from_argv(argv: list[str], hermes_home: Path, *, platform: str) -> Path | None:
    if not argv or any(_is_bundle_path_text(arg) for arg in argv):
        return None
    extracted = _extract_source_root_from_argv(argv, hermes_home)
    if extracted is not None:
        return extracted if not extracted.is_dir() else None
    default_root = hermes_home / "hermes-agent"
    if not default_root.exists() and _argv_references_source(argv, default_root, hermes_home, platform=platform):
        return default_root
    return None


def _is_dangling_source_argv(argv: list[str], hermes_home: Path, *, platform: str) -> bool:
    return _dangling_source_root_from_argv(argv, hermes_home, platform=platform) is not None


def _discover_launchd_services(
    hermes_home: Path,
    *,
    source_root: Path | None,
) -> tuple[list[SourceServiceRef], bool]:
    agents_dir = Path.home() / "Library" / "LaunchAgents"
    if not agents_dir.is_dir():
        return [], False
    found: list[SourceServiceRef] = []
    has_foreign = False
    try:
        plists = sorted(agents_dir.glob("*.plist"))
    except OSError:
        return [], False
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
        cmd_argv, cmd_text = _extract_launchd_command([str(a) for a in args])
        dangling_root: Path | None = None
        if source_root is not None:
            matches = _argv_references_source(cmd_argv, source_root, hermes_home, platform="darwin")
        else:
            dangling_root = _dangling_source_root_from_argv(cmd_argv, hermes_home, platform="darwin")
            matches = dangling_root is not None
        if not matches:
            continue
        service_home = _parse_launchd_hermes_home(data)
        if not _service_belongs_to_home(service_home, hermes_home):
            has_foreign = True
            continue
        is_gateway = label.startswith(("ai.hermes.gateway", "io.nousresearch.hermes-agent.gateway"))
        if is_gateway:
            profile = _resolve_service_profile(
                service_home, hermes_home, label, ("ai.hermes.gateway", "io.nousresearch.hermes-agent.gateway")
            )
            found.append(
                SourceServiceRef(
                    kind="launchd_gateway",
                    profile=profile,
                    identifier=label,
                    path=str(plist_path),
                    hermes_home=str(service_home) if service_home is not None else None,
                    source_root=str(dangling_root) if dangling_root is not None else None,
                )
            )
        elif "hermes" in label.lower() and ("dashboard" in cmd_text or "serve" in cmd_text):
            found.append(
                SourceServiceRef(
                    kind="launchd_dashboard",
                    profile="default",
                    identifier=label,
                    path=str(plist_path),
                    hermes_home=str(service_home) if service_home is not None else None,
                    source_root=str(dangling_root) if dangling_root is not None else None,
                )
            )
    return found, has_foreign


def _windows_startup_effective_text(text: str) -> str:
    """Include chained ``target = "..."`` launcher text when inspecting a Windows Startup wrapper."""
    chained = _parse_windows_startup_target(text)
    if not chained:
        return text
    candidate = Path(chained)
    if candidate.is_file():
        try:
            return f"{text}\n{_read_windows_script_text(candidate)}"
        except (OSError, UnicodeError):
            pass
    return text


def _discover_windows_services(
    hermes_home: Path,
    *,
    source_root: Path | None,
) -> tuple[list[SourceServiceRef], bool]:
    found: list[SourceServiceRef] = []
    has_foreign = False
    seen_ids: set[tuple[str, str]] = set()
    for profile, home in _profile_homes(hermes_home):
        svc_dir = home / "gateway-service"
        if not svc_dir.is_dir():
            continue
        for script in sorted(svc_dir.glob("Hermes_Gateway*")):
            if not script.name.lower().endswith(_WIN_LAUNCHER_EXTS):
                continue
            try:
                text = _read_windows_script_text(script)
            except (OSError, UnicodeError):
                continue
            dangling_root: Path | None = None
            if source_root is not None:
                matches = _text_references_source(text, source_root, hermes_home, platform="win32")
            else:
                dangling_root = _dangling_source_root_from_text(text, hermes_home)
                matches = dangling_root is not None
            if not matches:
                continue
            service_home = _parse_windows_script_hermes_home(text, default_home=home)
            if not _service_belongs_to_home(service_home, hermes_home, platform="win32"):
                has_foreign = True
                continue
            from hermes_cli.gateway_windows_launcher import task_base_path

            task_name = Path(task_base_path(str(script))).name
            key = ("windows_task", task_name.lower())
            if key not in seen_ids:
                seen_ids.add(key)
                found.append(
                    SourceServiceRef(
                        kind="windows_task",
                        profile=profile,
                        identifier=task_name,
                        path=str(script),
                        hermes_home=str(service_home) if service_home is not None else None,
                        source_root=str(dangling_root) if dangling_root is not None else None,
                    )
                )
    startup_dir = _windows_startup_dir()
    if startup_dir is not None and startup_dir.is_dir():
        for entry in sorted(startup_dir.glob("Hermes_Gateway*")):
            try:
                text = _read_windows_script_text(entry)
            except (OSError, UnicodeError):
                continue
            effective_text = _windows_startup_effective_text(text)
            dangling_startup_root: Path | None = None
            if source_root is not None:
                matches = _text_references_source(effective_text, source_root, hermes_home, platform="win32")
            else:
                dangling_startup_root = _dangling_source_root_from_text(effective_text, hermes_home)
                matches = dangling_startup_root is not None
            if not matches:
                continue
            service_home = _owner_from_windows_script(text)
            if not _service_belongs_to_home(service_home, hermes_home, platform="win32"):
                has_foreign = True
                continue
            profile = _resolve_service_profile(service_home, hermes_home, entry.name, ("Hermes_Gateway",))
            found.append(
                SourceServiceRef(
                    kind="windows_startup",
                    profile=profile,
                    identifier=entry.stem,
                    path=str(entry),
                    hermes_home=str(service_home) if service_home is not None else None,
                    source_root=str(dangling_startup_root) if dangling_startup_root is not None else None,
                )
            )
    return found, has_foreign
