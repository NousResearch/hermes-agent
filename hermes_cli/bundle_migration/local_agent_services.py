"""What starts the agent Hermes Light downloaded at login: systemd units, launchd agents, Windows tasks.

One class per service manager, with the steps ``local_agent`` composes: find the services that run from
the store, stop or start one, turn its login start off or on, and point its files at another build.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from html import escape
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
from typing import Literal
from xml.parsers.expat import ExpatError

from hermes_cli import gateway as gw
from hermes_cli.bundle_migration._paths import _norm_path_key, _profile_homes
from hermes_cli.bundle_migration.profile_wrappers import _inside
from hermes_cli.bundle_migration.services import (
    _launcher_ref_from_task_xml, _parse_launchd_hermes_home, _parse_systemd_hermes_home,
    _parse_windows_script_hermes_home, _parse_windows_startup_target, _query_windows_task_xml,
    _read_windows_script_text, _service_belongs_to_home, _windows_startup_dir,
)
from hermes_cli.gateway_bundled_env import systemd_literal, systemd_quoted
from hermes_cli.gateway_systemd_unit_text import unit_text_values
from hermes_constants import get_real_home
from utils.files import atomic_write_bytes

Status = Literal["ok", "busy", "in-use", "failed"]
PAYLOAD = "agent-payload"


class Refused(Exception):
    def __init__(self, status: Status, detail: str):
        super().__init__(detail)
        self.status = status


@dataclass(frozen=True)
class Unit:
    """One gateway service. *files* are all of its definitions, *path* the one that names it."""
    path: Path
    text: str
    home: Path | None
    files: tuple[Path, ...]

    def serves(self, home: Path, root: Path) -> bool:
        return (self.home or root).resolve() == home.resolve()


class ServiceManager:
    """The steps all three share. Where a definition's presence is what starts it at login, ``login_start``
    is None and ``disable``/``enable`` are never called."""

    def refuse_system_service(self, store: Path, root: Path) -> None:
        """Refuse when a service this user cannot change runs from *store*."""

    def find(self, store: Path, root: Path) -> list[Unit]:
        raise NotImplementedError

    def stop(self, unit: Unit) -> None:
        raise NotImplementedError

    def start(self, unit: Unit) -> bool:
        """Start a stopped service again. False when its manager only starts it at login."""
        raise NotImplementedError

    def login_start(self, unit: Unit) -> str | None:
        """What ``enable`` needs to turn this unit's login start on again; None when it is not on."""
        return None

    def disable(self, unit: Unit, login_start: str) -> None:
        raise NotImplementedError

    def enable(self, unit: Unit, login_start: str) -> None:
        raise NotImplementedError

    def reload(self) -> None:
        """Files were added, changed or removed."""

    def spellings(self, path: str) -> list[str]:
        """How a definition can write *path*."""
        return [path]

    def moved(self, text: str, store: Path, build: str) -> str:
        """*text* with every path into another build of *store* pointed at *build*."""
        for spelling in dict.fromkeys(s for at in (store, store.resolve()) for s in self.spellings(str(at))):
            text = re.sub(re.escape(spelling) + rf"([/\\])[^/\\\s\"':]+\1{PAYLOAD}",
                          lambda m, s=spelling: f"{s}{m[1]}{build}{m[1]}{PAYLOAD}", text)
        return text

    def move(self, units: list[Unit], store: Path, build: str, restarting: set[Path]) -> None:
        """Point *units* at *build*, all or none. *restarting*: homes whose gateway is restarted next."""
        before = {file: file.read_bytes() for unit in units for file in unit.files}
        after = {}
        for file, raw in before.items():
            wide = raw[:2] in (b"\xff\xfe", b"\xfe\xff")
            encoding, errors = ("utf-16", "strict") if wide else ("utf-8", "surrogateescape")
            text = raw.decode(encoding, errors)
            if (moved := self.moved(text, store, build)) != text:
                after[file] = moved.encode(encoding, errors)
        if not after:
            return
        try:
            for file, raw in after.items():
                atomic_write_bytes(file, raw)
            self.reload()
        except (Refused, OSError):
            for file in after:  # the next attempt must see the move as still owed
                atomic_write_bytes(file, before[file])
            raise


def _refuse_foreign(path: Path, home: Path | None, root: Path, platform: str) -> None:
    if not _service_belongs_to_home(home, root, platform=platform):
        raise Refused("in-use", f"{path} runs this agent for another Hermes home ({home})")


def _definitions(directory: Path, pattern: str) -> Iterator[Path]:
    return (path for path in sorted(directory.glob(pattern)) if not path.is_symlink() and path.is_file())


class Systemd(ServiceManager):
    def refuse_system_service(self, store: Path, root: Path) -> None:
        if system := self._units(gw._SYSTEM_UNIT_DIR, store, root):
            raise Refused("in-use", f"The system service {system[0].path} runs this agent; remove it with sudo first")

    def find(self, store: Path, root: Path) -> list[Unit]:
        return self._units(gw.user_systemd_unit_dir(), store, root)

    def _units(self, directory: Path, store: Path, root: Path) -> list[Unit]:
        units = []
        for path in _definitions(directory, "hermes-gateway*.service"):
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            if any(value.startswith("/") and _inside(Path(value), store) for value in unit_text_values(text)):
                home = _parse_systemd_hermes_home(text)
                _refuse_foreign(path, home, root, "linux")
                units.append(Unit(path, text, home, (path,)))
        return units

    def _ctl(self, *args: str, timeout: float = 30.0) -> str:
        try:
            done = gw._run_systemctl(list(args), capture_output=True, text=True, encoding="utf-8", errors="replace",
                                     stdin=subprocess.DEVNULL, timeout=timeout, check=False)
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            raise Refused("failed", f"systemctl {' '.join(args)}: {error}") from error
        result = done.stdout.strip()
        # is-enabled returns a nonzero exit status for an installed but disabled service.
        if done.returncode != 0 and not (args[0] == "is-enabled" and result == "disabled"):
            raise Refused("failed", f"systemctl {' '.join(args)}: {done.stderr.strip() or done.returncode}")
        return result

    def stop(self, unit: Unit) -> None:
        self._ctl("stop", unit.path.name, timeout=90.0)

    def start(self, unit: Unit) -> bool:
        self._ctl("start", unit.path.name, timeout=90.0)
        return True

    def login_start(self, unit: Unit) -> str | None:
        state = self._ctl("is-enabled", unit.path.name)
        return state if state in ("enabled", "enabled-runtime") else None

    @staticmethod
    def _scope(unit: Unit, login_start: str) -> tuple[str, ...]:
        return ("--runtime", unit.path.name) if login_start == "enabled-runtime" else (unit.path.name,)

    def disable(self, unit: Unit, login_start: str) -> None:
        self._ctl("disable", *self._scope(unit, login_start))

    def enable(self, unit: Unit, login_start: str) -> None:
        if self._ctl("is-enabled", unit.path.name) == "disabled":
            self._ctl("enable", *self._scope(unit, login_start))

    def reload(self) -> None:
        self._ctl("daemon-reload")

    def spellings(self, path: str) -> list[str]:
        quoted = systemd_quoted(path)[1:-1]
        return [quoted.replace("$", "$$"), quoted, systemd_literal(path), path]

    def move(self, units: list[Unit], store: Path, build: str, restarting: set[Path]) -> None:
        if any(self.moved(unit.text, store, build) != unit.text for unit in units):
            gw._prepare_service_launcher()  # a fresh build has no private launcher yet
        super().move(units, store, build, restarting)


class Launchd(ServiceManager):
    """launchd keeps the definition it loaded, so a changed file counts only after a bootout."""

    def find(self, store: Path, root: Path) -> list[Unit]:
        units = []
        for path in _definitions(Path(get_real_home()) / "Library" / "LaunchAgents", "ai.hermes.gateway*.plist"):
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            if not any(f"{s}/" in text for at in (store, store.resolve()) for s in self.spellings(str(at))):
                continue
            try:
                data = plistlib.loads(path.read_bytes())
            except (ValueError, ExpatError) as error:
                raise Refused("failed", f"{path} cannot be read: {error}") from error
            home = _parse_launchd_hermes_home(data)
            _refuse_foreign(path, home, root, "darwin")
            units.append(Unit(path, text, home, (path,)))
        return units

    def spellings(self, path: str) -> list[str]:
        # ProgramArguments holds a shell command inside a JavaScript string (launchd_program_arguments).
        return list(dict.fromkeys(escape(text) for text in (path, json.dumps(path)[1:-1])))

    def stop(self, unit: Unit) -> None:
        from hermes_cli.gateway_launchd import _LAUNCHD_JOB_UNLOADED_EXIT_CODES, _probe_launchd_domain_for_label

        label = unit.path.stem
        target = f"{_probe_launchd_domain_for_label(label)}/{label}"
        try:
            done = subprocess.run(["launchctl", "bootout", target], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=90, check=False)
        except (OSError, subprocess.SubprocessError) as error:
            raise Refused("failed", f"launchctl bootout {target}: {error}") from error
        if done.returncode and done.returncode not in _LAUNCHD_JOB_UNLOADED_EXIT_CODES:
            raise Refused("failed", f"launchctl bootout {target}: {done.stderr.strip() or done.returncode}")

    def start(self, unit: Unit) -> bool:
        from hermes_cli.gateway_launchd import _launchctl_bootstrap, _probe_launchd_domain_for_label

        label = unit.path.stem
        try:
            _launchctl_bootstrap(_probe_launchd_domain_for_label(label), unit.path, label)  # RunAtLoad starts it
        except (OSError, subprocess.SubprocessError) as error:
            raise Refused("failed", f"launchctl bootstrap {label}: {error}") from error
        return True

    def move(self, units: list[Unit], store: Path, build: str, restarting: set[Path]) -> None:
        # `gateway restart` rewrites and reloads the agent of a running gateway, and only while it is stale.
        idle = [unit for unit in units if (unit.home is None or unit.home.resolve() not in restarting)
                and self.moved(unit.text, store, build) != unit.text]
        super().move(idle, store, build, restarting)
        for unit in idle:
            self.stop(unit)  # the next login loads the moved one


class WindowsLogin(ServiceManager):
    r"""``gateway install``: scripts in ``<home>\gateway-service``, started by a task or a Startup entry."""

    def find(self, store: Path, root: Path) -> list[Unit]:
        startup = _windows_startup_dir()
        entries = list(_definitions(startup, "Hermes_Gateway*")) if startup else []
        units = []
        for _profile, home in _profile_homes(root):
            scripts: dict[str, list[Path]] = {}
            for path in _definitions(home / "gateway-service", "Hermes_Gateway*"):
                if path.suffix.lower() in (".cmd", ".vbs"):
                    scripts.setdefault(path.name.split(".")[0], []).append(path)
            for name, files in scripts.items():
                text = "\n".join(_read_windows_script_text(path) for path in files)
                if not self._runs_from(text, store):
                    continue
                launcher = home / "gateway-service" / f"{name}.vbs"
                service_home = _parse_windows_script_hermes_home(text, default_home=home)
                _refuse_foreign(launcher, service_home, root, "win32")
                files += [entry for entry in entries if self._chains(entry, launcher)]
                units.append(Unit(launcher, text, service_home, tuple(files)))
        return units

    @staticmethod
    def _runs_from(text: str, store: Path) -> bool:
        folded = text.casefold()
        return any(f"{at}{os.sep}".casefold() in folded for at in (store, store.resolve()))

    @staticmethod
    def _chains(entry: Path, launcher: Path) -> bool:
        target = _parse_windows_startup_target(_read_windows_script_text(entry))
        return target is not None and _norm_path_key(Path(target)) == _norm_path_key(launcher)

    @staticmethod
    def _schtasks(*args: str) -> None:
        from hermes_cli.gateway_windows import _exec_schtasks

        code, out, err = _exec_schtasks(list(args))
        if code:
            raise Refused("failed", f"schtasks {args[0]}: {(err or out).strip() or code}")

    def stop(self, unit: Unit) -> None:
        from hermes_cli.gateway_windows import _exec_schtasks
        from hermes_cli.gateway_windows_startup import cancel_pending_relaunches

        cancel_pending_relaunches(unit.path.with_suffix(".cmd"))
        if self.login_start(unit):
            _exec_schtasks(["/End", "/TN", unit.path.stem])  # nonzero when it is not running

    def start(self, unit: Unit) -> bool:
        return False

    def login_start(self, unit: Unit) -> str | None:
        xml, unreadable = _query_windows_task_xml(unit.path.stem)
        if unreadable:
            raise Refused("failed", f"The scheduled task {unit.path.stem} cannot be read")
        target = _launcher_ref_from_task_xml(xml) if xml else None
        ours = target and _norm_path_key(Path(target).with_suffix(".vbs")) == _norm_path_key(unit.path)
        return xml if ours else None

    def disable(self, unit: Unit, login_start: str) -> None:
        self._schtasks("/Delete", "/F", "/TN", unit.path.stem)

    def enable(self, unit: Unit, login_start: str) -> None:
        if self.login_start(unit):
            return
        definition = unit.path.with_suffix(".task.xml")
        definition.write_text(login_start, encoding="utf-16", newline="")
        try:
            self._schtasks("/Create", "/F", "/TN", unit.path.stem, "/XML", str(definition))
        finally:
            definition.unlink(missing_ok=True)


def service_manager() -> ServiceManager:
    return {"darwin": Launchd, "win32": WindowsLogin}.get(sys.platform, Systemd)()
