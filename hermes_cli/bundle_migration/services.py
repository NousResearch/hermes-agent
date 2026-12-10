"""Platform service discovery (systemd, launchd, Windows Task Scheduler / Startup)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shlex
import sys
from xml.parsers.expat import ExpatError

from hermes_cli.bundle_migration._paths import (
    _argv_references_source,
    _is_bundle_path_text,
    _norm_path_key,
    _profile_homes,
    _text_references_source,
)
from hermes_cli.bundle_migration.launchers import _extract_source_root_from_text
from hermes_cli.bundle_migration.models import SourceServiceRef

_WIN_SET_ENV_RE = re.compile(
    r"""^\s*(?:set\s+)?"?HERMES_HOME\s*=\s*([^"\r\n]+)"?\s*$""",
    re.IGNORECASE | re.MULTILINE,
)
_WIN_VBS_ENV_RE = re.compile(
    r"""HERMES_HOME["']?\s*\)\s*=\s*["']([^"'\r\n]+)["']""",
    re.IGNORECASE,
)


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


def _native_default_home() -> Path:
    return Path.home() / ".hermes"  # health: allow HX001 -- default home fallback for service unit without HERMES_HOME


def _service_belongs_to_home(service_home: Path | None, hermes_home: Path) -> bool:
    """True only when a service targets *hermes_home* (or one of its live profiles)."""
    allowed = _allowed_home_keys(hermes_home)
    if service_home is not None:
        return _norm_path_key(service_home) in allowed
    # When a service omits HERMES_HOME, the OS launches it against the user's default ~/.hermes root.
    return _norm_path_key(_native_default_home()) in allowed


def _target_service_suffix(expected_home: Path, profile: str) -> str:
    if profile and profile != "default":
        return profile
    if _norm_path_key(expected_home) == _norm_path_key(_native_default_home()):
        return ""
    try:
        resolved = expected_home.resolve()
    except OSError:
        resolved = expected_home
    return hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]


def _check_pinned_owner(service_path: Path, pinned: Path | None, expected_key: str) -> tuple[Path, Path] | None:
    if pinned is not None:
        return (service_path, pinned) if _norm_path_key(pinned) != expected_key else None
    native_default = _native_default_home()
    return (service_path, native_default) if _norm_path_key(native_default) != expected_key else None


def find_foreign_target_service(
    profile: str,
    *,
    system: bool,
    home: Path,
    platform: str,
) -> tuple[Path, Path] | None:
    """Return ``(service_path, foreign_home)`` if the target gateway unit/plist belongs to another home."""
    expected_home = home if (not profile or profile == "default") else (home / "profiles" / profile)
    expected_key = _norm_path_key(expected_home)
    suffix = _target_service_suffix(expected_home, profile)

    if platform == "linux":
        if system:
            unit_dir = Path("/etc/systemd/system")
        else:
            xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
            unit_dir = (Path(xdg) if xdg else Path.home() / ".config") / "systemd" / "user"
        unit_path = unit_dir / (f"hermes-gateway-{suffix}.service" if suffix else "hermes-gateway.service")
        if not (unit_path.exists() or unit_path.is_symlink()):
            return None
        try:
            pinned = _parse_systemd_hermes_home(unit_path.read_text(encoding="utf-8-sig"))
        except OSError:
            return (unit_path, Path("<unreadable>"))
        return _check_pinned_owner(unit_path, pinned, expected_key)

    if platform == "darwin":
        plist_path = (
            Path.home()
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
        return _check_pinned_owner(plist_path, pinned, expected_key)

    if platform == "win32":
        task_name = f"Hermes_Gateway_{suffix}" if suffix else "Hermes_Gateway"
        appdata = os.environ.get("APPDATA", "").strip()
        candidates: list[Path] = [
            expected_home / "gateway-service" / f"{task_name}.vbs",
            expected_home / "gateway-service" / f"{task_name}.cmd",
        ]
        if appdata:
            startup = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
            candidates.extend((startup / f"{task_name}.vbs", startup / f"{task_name}.cmd"))
        for script_path in candidates:
            if not (script_path.exists() or script_path.is_symlink()):
                continue
            try:
                pinned = _parse_windows_script_hermes_home(script_path.read_text(encoding="utf-8-sig"))
            except OSError:
                return (script_path, Path("<unreadable>"))
            owner_conflict = _check_pinned_owner(script_path, pinned, expected_key)
            if owner_conflict is not None:
                return owner_conflict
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
            val = val.strip()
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
    for pattern in (_WIN_SET_ENV_RE, _WIN_VBS_ENV_RE):
        match = pattern.search(text)
        if match and match.group(1).strip():
            return Path(os.path.expandvars(match.group(1).strip()))
    return default_home


def _is_dangling_source_text(text: str, hermes_home: Path) -> bool:
    if not text or _is_bundle_path_text(text):
        return False
    extracted = _extract_source_root_from_text(text, hermes_home)
    if extracted is not None:
        return not extracted.is_dir()
    default_root = hermes_home / "hermes-agent"
    if not default_root.exists() and _text_references_source(text, default_root, hermes_home):
        return True
    return False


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


_PENDING_REREGISTER_FILENAME = ".bundle-migration-pending-services.json"


def pending_reregister_path(hermes_home: Path) -> Path:
    return hermes_home / _PENDING_REREGISTER_FILENAME


def load_pending_reregister_services(hermes_home: Path) -> list[SourceServiceRef]:
    """Return gateway service profiles whose bundled re-registration previously failed and must be retried."""
    path = pending_reregister_path(hermes_home)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    from hermes_constants import PROFILE_ID_RE

    refs: list[SourceServiceRef] = []
    seen: set[tuple[str, bool]] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        profile = str(entry.get("profile") or "default").strip() or "default"
        if profile != "default" and not PROFILE_ID_RE.match(profile):
            continue
        is_system = bool(entry.get("is_system", False))
        key = (profile, is_system)
        if key in seen:
            continue
        seen.add(key)
        suffix = ":system" if is_system else ""
        refs.append(
            SourceServiceRef(
                kind="pending_reregister",
                profile=profile,
                identifier=f"pending-gateway:{profile}{suffix}",
                path=str(path),
                hermes_home=str(hermes_home),
            )
        )
    return refs


def save_pending_reregister_services(hermes_home: Path, pending: list[tuple[str, bool]]) -> bool:
    """Persist failed/in-flight bundled gateway re-registrations atomically, or clear when empty."""
    path = pending_reregister_path(hermes_home)
    deduped = list(dict.fromkeys((str(p or "default"), bool(is_sys)) for p, is_sys in pending))
    if not deduped:
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError:
            return False
    payload = [{"profile": prof, "is_system": is_sys} for prof, is_sys in deduped]
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _pending_pairs(hermes_home: Path) -> list[tuple[str, bool]]:
    return [
        (ref.profile, ref.identifier.endswith(":system"))
        for ref in load_pending_reregister_services(hermes_home)
    ]


def record_pending_reregister_service(hermes_home: Path, entry: tuple[str, bool]) -> tuple[bool, bool]:
    """Durably record one gateway re-registration obligation before deleting its old unit.

    Returns ``(persisted_ok, already_present)``.
    """
    existing = _pending_pairs(hermes_home)
    if entry in existing:
        return True, True
    return save_pending_reregister_services(hermes_home, [*existing, entry]), False


def clear_pending_reregister_service(hermes_home: Path, entry: tuple[str, bool]) -> bool:
    """Remove one completed (or rolled-back) obligation from the pending retry marker."""
    existing = _pending_pairs(hermes_home)
    remaining = [item for item in existing if item != entry]
    if len(remaining) == len(existing):
        return True
    return save_pending_reregister_services(hermes_home, remaining)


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
            matches = (
                _text_references_source(text, source_root, hermes_home, platform="linux")
                if source_root is not None
                else _is_dangling_source_text(text, hermes_home)
            )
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


def _extract_source_root_from_argv(argv: list[str], hermes_home: Path) -> Path | None:
    """Extract a source checkout root from exact argv tokens without breaking paths with spaces."""
    for arg in argv:
        if not arg or _is_bundle_path_text(arg):
            continue
        norm = arg.replace("\\", "/")
        for marker in ("/.venv/", "/venv/"):
            idx = norm.find(marker)
            if idx > 0:
                candidate = Path(arg[:idx])
                if candidate.is_absolute():
                    return candidate
        if norm.endswith("/.hermes/bin/hermes") or norm.endswith("/.hermes/bin/hermes-acp"):
            idx = norm.rfind("/.hermes/bin/")
            if idx > 0:
                candidate = Path(arg[:idx])
                if candidate.is_absolute():
                    return candidate
        installs_match = re.search(r"installs[/\\]([0-9a-f]{16})[/\\]", arg, re.IGNORECASE)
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


def _is_dangling_source_argv(argv: list[str], hermes_home: Path, *, platform: str) -> bool:
    if not argv or any(_is_bundle_path_text(arg) for arg in argv):
        return False
    extracted = _extract_source_root_from_argv(argv, hermes_home)
    if extracted is not None:
        return not extracted.is_dir()
    default_root = hermes_home / "hermes-agent"
    return not default_root.exists() and _argv_references_source(argv, default_root, hermes_home, platform=platform)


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
        matches = (
            _argv_references_source(cmd_argv, source_root, hermes_home, platform="darwin")
            if source_root is not None
            else _is_dangling_source_argv(cmd_argv, hermes_home, platform="darwin")
        )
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
                )
            )
    return found, has_foreign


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
            if script.suffix.lower() not in {".vbs", ".cmd"}:
                continue
            try:
                text = script.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            matches = (
                _text_references_source(text, source_root, hermes_home, platform="win32")
                if source_root is not None
                else _is_dangling_source_text(text, hermes_home)
            )
            if not matches:
                continue
            service_home = _parse_windows_script_hermes_home(text, default_home=home)
            if not _service_belongs_to_home(service_home, hermes_home):
                has_foreign = True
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
                        hermes_home=str(service_home) if service_home is not None else None,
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
                matches = (
                    _text_references_source(text, source_root, hermes_home, platform="win32")
                    if source_root is not None
                    else _is_dangling_source_text(text, hermes_home)
                )
                if not matches:
                    continue
                service_home = _parse_windows_script_hermes_home(text)
                if not _service_belongs_to_home(service_home, hermes_home):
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
                    )
                )
    return found, has_foreign
