"""Platform service discovery (systemd, launchd, Windows Task Scheduler / Startup)."""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shlex
import sys
from xml.parsers.expat import ExpatError

from hermes_cli.bundle_migration._paths import _profile_homes, _text_references_source
from hermes_cli.bundle_migration.models import SourceServiceRef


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
