"""The gateway's sign-in launcher on a Microsoft Store (MSIX) install.

A Store install runs from a versioned folder under ``WindowsApps``. Windows runs files there only
for processes that carry the package's identity, and Task Scheduler and Explorer start the sign-in
launcher without it, so a launcher that runs the bundled ``python.exe`` never starts the gateway
(#154335). On a Store install the launcher runs the package's app execution alias instead, which
Windows starts inside the package. Every other start (``hermes gateway start``/``restart``, an
ensure from the desktop app) comes from a process that already carries the identity and keeps
running Python directly.

Every package update replaces the versioned folder, and a Store install has no ``hermes update`` to
re-render the launcher afterwards, so the launcher repair that runs on the next ensure lives here.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import importlib
import logging
import ntpath
import os
from pathlib import Path
import re
import sys

from hermes_cli.gateway_runtime_service_identity import (
    _vbs_identity,
    launcher_spec_identity,
    launcher_text,
    read_definition,
)
from hermes_cli.gateway_windows_launcher import LAUNCHER_SUFFIX, parse_launcher_spec, task_base_path
from hermes_platform.resolver.windows_package import (
    alias_present,
    app_execution_alias,
    package_full_name,
)

logger = logging.getLogger(__name__)


class AliasUnavailable(RuntimeError):
    """A Store install whose app execution alias is off or absent: no sign-in launcher can start it."""


def _w():
    from hermes_cli import gateway_windows  # facade binding is the seam for tests

    return gateway_windows


def vbs_runtime_available() -> bool:
    """Whether this Windows can still run a legacy ``.vbs`` launcher; assumed so when the resolver can't say."""
    try:
        from hermes_platform.resolver.windows_system import vbs_runtime_available as probe
    except ImportError:  # partly updated install, or a process holding the resolver from before the update
        return True
    return probe()


def _python() -> str:
    from hermes_cli.gateway import get_python_path

    return get_python_path()


def is_packaged_program(path: str) -> bool:
    """Whether ``path`` lies inside an installed package, where only the package itself may run it."""
    return package_full_name(path, os.environ) is not None


def _alias_name() -> str:
    """This install's CLI launcher name: the package declares one alias per payload launcher, and a
    desktop channel build names its CLI ``hermes-<channel>`` so it never shadows a stable ``hermes``."""
    pm_env = importlib.import_module("pm.environments")
    if (own_name := getattr(pm_env, "own_cli_command_name", None)) is not None:
        return own_name()
    # v0.23.6 processes cache pm.environments at boot before own_cli_command_name existed.
    from hermes_cli._startup_fast import project_root_str
    try:
        return pm_env.cli_command_name(Path(project_root_str()))
    except (AttributeError, RuntimeError, ValueError, OSError):
        return "hermes"


def _gateway_alias_name() -> str:
    """GUI-subsystem sign-in launcher alias name (``hermes-gateway``, or ``hermes-<channel>-gateway``)."""
    return f"{_alias_name()}-gateway"


def own_alias(python_exe: str) -> str | None:
    """The per-package CLI alias path for the package ``python_exe`` belongs to; ``None`` off a Store
    install. Only this package can own that path (see ``app_execution_alias``)."""
    full_name = package_full_name(python_exe, os.environ)
    return app_execution_alias(_alias_name(), full_name, os.environ) if full_name else None


def own_gateway_alias(python_exe: str) -> str | None:
    """The per-package GUI-subsystem gateway alias path (``hermes-gateway.exe``) a sign-in task or
    Startup shortcut runs for the package ``python_exe`` belongs to; ``None`` off a Store install."""
    full_name = package_full_name(python_exe, os.environ)
    return app_execution_alias(_gateway_alias_name(), full_name, os.environ) if full_name else None


def alias_unavailable_message() -> str:
    return (f"Windows starts this Microsoft Store install at sign-in only through its app execution alias, "
            f"and the alias is turned off. Turn on Settings > Apps > Advanced app settings > "
            f"App execution aliases > Hermes ({_gateway_alias_name()}.exe). Until then, the gateway starts when "
            f"you open the Hermes desktop app.")


@dataclass(frozen=True)
class LogonProgram:
    """The program a sign-in launcher runs, ahead of ``[--profile X] gateway run``.

    ``requires``: the per-package GUI-subsystem app execution alias (``hermes-gateway.exe``) the task
    and Startup shortcut invoke on a Store install. Gone once the package is uninstalled, so the
    launcher exits quietly with 0 instead of looping on a missing program.
    """

    argv: tuple[str, ...]
    requires: str | None = None

    def cmd_guard(self) -> list[str]:
        return [f"if not exist {_w()._quote_cmd_script_arg(self.argv[0])} exit /b 0"] if self.requires else []


def logon_program(python_exe: str) -> LogonProgram:
    """``python -m hermes_cli.main`` off a Store install; on one, the package's CLI alias paired with
    its GUI gateway alias in ``requires``. Raises :class:`AliasUnavailable` when the gateway alias is
    absent: a launcher that cannot run is never written."""
    if not is_packaged_program(python_exe):
        return LogonProgram((python_exe, "-m", "hermes_cli.main"))
    gui_alias = own_gateway_alias(python_exe)
    cli_alias = own_alias(python_exe)
    if gui_alias is None or cli_alias is None or not alias_present(gui_alias):
        raise AliasUnavailable(alias_unavailable_message())
    return LogonProgram((cli_alias,), requires=gui_alias)


def is_own_alias(executable: str) -> bool:
    """Whether ``executable`` is this Store install's own CLI alias path; always False off a Store install."""
    alias = own_alias(_python())
    return alias is not None and ntpath.normcase(ntpath.normpath(executable)) == ntpath.normcase(ntpath.normpath(alias))


def is_own_gateway_alias(executable: str) -> bool:
    """Whether ``executable`` is this Store install's own GUI gateway alias path; always False off a Store install."""
    alias = own_gateway_alias(_python())
    return alias is not None and ntpath.normcase(ntpath.normpath(executable)) == ntpath.normcase(ntpath.normpath(alias))


def _read_launcher_file(path: Path) -> tuple[Path, str, str | None] | None:
    try:
        raw = read_definition(path)
        if path.name.lower().endswith(LAUNCHER_SUFFIX):
            configured, argv, requires = launcher_spec_identity(raw)
            return path, configured, requires or (argv[0] if argv else None)
        configured, argv = _vbs_identity(launcher_text(raw))
        return path, configured, argv[0] if argv else None
    except (OSError, ValueError):
        return None


def _launcher_identity(
    home: Path, task_name: str, *, launcher_path: Path | None = None
) -> tuple[Path, str, str | None] | None:
    """``(launcher, configured home, program)`` of ``home``'s launcher, or ``None`` when there is no
    launcher this installer wrote. Prefers ``.launcher.json`` and falls back to legacy ``.vbs``."""
    if launcher_path is not None:
        return _read_launcher_file(launcher_path)
    safe = _w()._sanitize_filename(task_name)
    service_dir = home / "gateway-service"
    for candidate in (service_dir / f"{safe}{LAUNCHER_SUFFIX}", service_dir / f"{safe}.vbs"):
        if (found := _read_launcher_file(candidate)) is not None:
            return found
    return None


def _cannot_start(program: str) -> bool:
    """Whether a sign-in start of a launcher running ``program`` can never reach the gateway: a program
    inside a package (no identity at sign-in), or this install's alias while it is turned off."""
    return (
        is_packaged_program(program)
        or (is_own_gateway_alias(program) or is_own_alias(program)) and not alias_present(program)
    )


def launcher_blocked(home: Path, task_name: str, *, launcher_path: Path | None = None) -> bool:
    """Whether ``home``'s launcher runs a program a sign-in start cannot (see ``_cannot_start``)."""
    found = _launcher_identity(home, task_name, launcher_path=launcher_path)
    if found is None or found[2] is None:
        return False
    if found[0].suffix.lower() == ".vbs" and (not vbs_runtime_available() or _needs_repair(found[2])):
        return True
    return _cannot_start(found[2])


def _cmd_for_launcher(launcher: Path) -> Path:
    base = Path(task_base_path(str(launcher)))
    return base.with_name(base.name + ".cmd")


def _registered_task_command(xml: str) -> str | None:
    from defusedxml import ElementTree as SafeET
    from defusedxml.common import DefusedXmlException

    try:
        task = SafeET.fromstring(xml)
    except (SafeET.ParseError, DefusedXmlException):
        return None
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    raw = task.findtext("t:Actions/t:Exec/t:Command", "", ns).strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    return raw or None


def _registered_launcher_info(home: Path, task_name: str) -> tuple[Path | None, str | None]:
    """``(launcher_path, task_command)`` from the active Scheduled Task or Startup entry. Both ``None`` for
    a task Windows does not describe: a Startup entry beside it says nothing about what the task runs."""
    from hermes_cli.gateway_runtime_service_identity import windows_task_launcher_path

    w = _w()
    with contextlib.suppress(OSError, RuntimeError):
        if w.is_task_registered():
            xml = w._query_scheduled_task_xml(task_name)
            return (windows_task_launcher_path(xml), _registered_task_command(xml)) if xml else (None, None)
    safe = w._sanitize_filename(task_name)
    startup_entry = None
    with contextlib.suppress(OSError, RuntimeError):
        startup_entry = w.get_startup_entry_path()
    if startup_entry is not None and startup_entry.exists():
        if startup_entry.suffix.lower() == ".lnk":
            from hermes_cli.gateway_migrate_backends_windows import lnk_command

            with contextlib.suppress(OSError):
                cmd = lnk_command(startup_entry.read_bytes()) or ()
                for part in reversed(cmd):
                    if part.lower().endswith(LAUNCHER_SUFFIX):
                        return Path(part), (cmd[0] if cmd else None)
        elif startup_entry.suffix.lower() == ".vbs":
            return home / "gateway-service" / f"{safe}.vbs", None
    with contextlib.suppress(OSError, RuntimeError):
        for legacy in w._legacy_startup_entry_paths():
            if legacy.exists() and legacy.suffix.lower() == ".vbs":
                return home / "gateway-service" / f"{safe}.vbs", None
    return None, None


def autostart_problem() -> str | None:
    """Why this install's sign-in auto-start cannot start the gateway, or ``None``.
    ``hermes gateway status`` prints it instead of a healthy auto-start.

    Judged by the program the installed launcher runs: a script install's working launcher in the
    shared home is fine whatever this install's alias does. Without a launcher of this installer's,
    the question is only whether one could be written.
    """
    w = _w()
    home, task_name = w._hermes_home(), w.get_task_name()
    registered_path, task_cmd = _registered_launcher_info(home, task_name)
    found = _launcher_identity(home, task_name, launcher_path=registered_path)
    if found is not None and found[0].suffix.lower() == ".vbs" and not vbs_runtime_available():
        return ("the installed login item still uses VBScript (.vbs), which is unavailable on this "
                "Windows build. Repair: hermes gateway install")
    if task_cmd and ntpath.basename(task_cmd).lower() == "pythonw.exe" and _needs_repair(task_cmd):
        return ("the installed login item still runs an outdated pythonw.exe launcher. "
                "Repair: hermes gateway install")
    python = _python()
    if not is_packaged_program(python):
        return None
    program = found[2] if found else None
    if program is not None and not _cannot_start(program):
        return None
    try:
        logon_program(python)
    except AliasUnavailable as exc:
        return str(exc)
    if program is None:
        return None
    # The alias is there, so a launcher that cannot start runs Python inside the package.
    return ("the launcher runs Python inside the app package, which Windows does not allow at sign-in. "
            "Repair: hermes gateway install")


def _needs_repair(program: str) -> bool:
    """Whether a launcher running ``program`` can never start the gateway and is this install's to repair.

    A Store install repairs only launchers that cannot start: a program inside a package never starts
    at sign-in (#154335) and a package update deletes the versioned folder it names (#150448), and
    this install's alias may be turned off. A script install sharing the home keeps its own launcher
    for its own ``hermes update``, working or not. Elsewhere the rule is unchanged: an interpreter
    that no longer exists.
    """
    if is_packaged_program(_python()):
        return _cannot_start(program)
    path = Path(program)
    try:
        return path.is_absolute() and not path.exists()
    except OSError:  # Path.exists() raises on access denied before Python 3.13: not provably dead
        return False


def refresh_dead_launcher(home: Path, task_name: str) -> bool:
    """Re-render ``home``'s launcher files when their program can never start the gateway; True if rewritten.

    A Store install has no ``hermes update`` to re-render them, so ensure does. Only a launcher this
    installer wrote for ``home`` is touched, and only its files: the Scheduled Task and Startup entry
    themselves are left unchanged (non-destructive ensure contract). With the alias off the launcher
    is left as it is: nothing could replace it with one that runs.
    """
    found = _launcher_identity(home, task_name)
    if found is None or found[2] is None or not _needs_repair(found[2]):
        return False
    launcher, configured, program = found
    try:
        if os.path.normcase(str(Path(configured).resolve())) != os.path.normcase(str(home.resolve())):
            return False
    except OSError:  # an unreadable home cannot be proved to be ``home``: discovery must keep going
        return False
    w = _w()
    cmd_path = _cmd_for_launcher(launcher)
    try:
        # The installed spelling, which the gate proved is ``home``: ensure passes a resolved, normcased home.
        rendered = w._render_launchers(w._launcher_settings(Path(configured)), cmd_path)
    except AliasUnavailable as exc:
        logger.warning("Kept the gateway launcher %s: %s", launcher, exc)
        return False
    rewritten = False
    # One file at a time: the task and the Startup entry run the .launcher.json spec, so a broken .cmd
    # helper must not hold its repair back, and no failure here may stop discovery from querying the task.
    for path, content, encoding in rendered:
        try:
            if not path.exists() or path.read_bytes() != content.encode(encoding):
                w._write_launcher_scripts([(path, content, encoding)])
                rewritten = True
        except OSError:
            logger.warning("Could not re-render the gateway launcher %s", path, exc_info=True)
    if rewritten:
        logger.info("Re-rendered the gateway launcher %s: %s can never start the gateway", launcher, program)
    return rewritten


def task_launcher_script() -> Path | None:
    """The launcher an automatic repair of the task or the Startup entry points them at.

    Normally re-rendered for this install. On a Store install, a working launcher that runs another
    install's program (a script install sharing the home) is left untouched by returning ``None``:
    automatic paths never take auto-start over from it or rewrite its registration with a versioned
    Store ``gateway_windows_launcher.py`` path; only an explicit ``hermes gateway install`` does. A
    working launcher of another package is left alone by every install.
    """
    w = _w()
    if runs_store_launcher(w._hermes_home(), w.get_task_name()):
        return None
    if is_packaged_program(_python()):
        if _runs_script_install_cmd(w._hermes_home(), w.get_task_name()):
            return None
        found = _launcher_identity(w._hermes_home(), w.get_task_name())
        if found:
            program = found[2]
            if (
                program
                and not _cannot_start(program)
                and not is_own_gateway_alias(program)
                and not is_own_alias(program)
                and _exists(program)
            ):
                return None
    return w._write_task_script()


def _runs_script_install_cmd(home: Path, task_name: str) -> bool:
    """Whether the task runs the ``.cmd`` itself, as the oldest script installs registered it: rewriting
    that file already changes what sign-in starts."""
    _launcher, command = _registered_launcher_info(home, task_name)
    if command is None or not command.lower().endswith(".cmd"):
        return False
    try:
        programs = re.findall(r'[A-Za-z]:\\[^"\r\n]*?\.exe', launcher_text(read_definition(Path(command))), re.IGNORECASE)
        return not any(is_packaged_program(program) or is_own_alias(program) for program in programs)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):  # it may work: not provably ours to replace
        return True


_VBS_ALIAS_GUARD = re.compile(
    r'If Not CreateObject\("Scripting\.FileSystemObject"\)\.FileExists\("((?:[^"\r\n]|"")*)"\) Then WScript\.Quit 0')


def runs_store_launcher(home: Path, task_name: str) -> bool:
    """Whether the login item of ``home`` starts another package's install (the Store app, or the package
    downloaded directly) through an alias that is still there: no update or repair may take auto-start
    over from it."""
    launcher, command = _registered_launcher_info(home, task_name)
    if launcher is not None and command is not None:
        return _starts_store_alias(launcher)
    # Windows does not describe the task, or a legacy entry names no program: judge each file it may run.
    base = home / "gateway-service" / _w()._sanitize_filename(task_name)
    return any(_starts_store_alias(base.with_name(base.name + suffix)) for suffix in (LAUNCHER_SUFFIX, ".vbs"))


def _starts_store_alias(launcher: Path) -> bool:
    """Whether ``launcher`` runs an alias that is there and is not this install's own."""
    try:
        text = launcher_text(read_definition(launcher))
        if launcher.name.lower().endswith(LAUNCHER_SUFFIX):
            alias = parse_launcher_spec(text).requires
        else:
            guard = _VBS_ALIAS_GUARD.search(text)
            alias = guard[1].replace('""', '"') if guard else None
    except (OSError, ValueError):
        return False
    return alias is not None and alias_present(alias) and not (is_own_gateway_alias(alias) or is_own_alias(alias))


def registered_task_can_start(home: Path, task_name: str) -> bool:
    """Whether the registered task provably reaches the gateway at sign-in, so nothing beside it is needed.
    A task or launcher that cannot be read or verified does not count."""
    registered, _command = _registered_launcher_info(home, task_name)
    return (registered is not None and _read_launcher_file(registered) is not None
            and autostart_problem() is None and not launcher_blocked(home, task_name, launcher_path=registered))


def _exists(program: str) -> bool:
    try:
        return Path(program).is_file()
    except OSError:  # access denied before Python 3.13: not provably runnable
        return False
