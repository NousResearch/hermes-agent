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

from dataclasses import dataclass
import importlib
import logging
import ntpath
import os
from pathlib import Path

from hermes_cli.gateway_runtime_service_identity import (
    _vbs_identity,
    launcher_alias_guard,
    launcher_text,
    read_definition,
)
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


def own_alias(python_exe: str) -> str | None:
    """The per-package alias path a sign-in launcher runs for the package ``python_exe`` belongs to;
    ``None`` off a Store install. Only this package can own that path (see ``app_execution_alias``)."""
    full_name = package_full_name(python_exe, os.environ)
    return app_execution_alias(_alias_name(), full_name, os.environ) if full_name else None


def alias_unavailable_message() -> str:
    return (f"Windows starts this Microsoft Store install at sign-in only through its app execution alias, "
            f"and the alias is turned off. Turn on Settings > Apps > Advanced app settings > "
            f"App execution aliases > Hermes ({_alias_name()}.exe). Until then, the gateway starts when "
            f"you open the Hermes desktop app.")


@dataclass(frozen=True)
class LogonProgram:
    """The program a sign-in launcher runs, ahead of ``[--profile X] gateway run``.

    ``requires``: a file the launcher must find before it runs anything. A Store install's alias is
    gone once the package is uninstalled, while nothing removes the task or the Startup entry; the
    launcher then ends quietly with 0 instead of a script error and a restart every minute.
    """

    argv: tuple[str, ...]
    requires: str | None = None

    def vbs_guard(self) -> list[str]:
        return [launcher_alias_guard(self.requires)] if self.requires else []

    def cmd_guard(self) -> list[str]:
        return [f"if not exist {_w()._quote_cmd_script_arg(self.requires)} exit /b 0"] if self.requires else []


def logon_program(python_exe: str) -> LogonProgram:
    """``python -m hermes_cli.main`` off a Store install; on one, the package's alias. Raises
    :class:`AliasUnavailable` when no alias is there: a launcher that cannot run is never written."""
    if not is_packaged_program(python_exe):
        return LogonProgram((python_exe, "-m", "hermes_cli.main"))
    alias = own_alias(python_exe)
    if alias is None or not alias_present(alias):
        raise AliasUnavailable(alias_unavailable_message())
    return LogonProgram((alias,), requires=alias)


def is_own_alias(executable: str) -> bool:
    """Whether ``executable`` is this Store install's own alias path (``own_alias`` of the interpreter
    the launchers are rendered for); always False off a Store install."""
    alias = own_alias(_python())
    return alias is not None and ntpath.normcase(ntpath.normpath(executable)) == ntpath.normcase(ntpath.normpath(alias))


def _launcher_identity(home: Path, task_name: str) -> tuple[Path, str, str | None] | None:
    """``(vbs, configured home, program)`` of ``home``'s launcher, or ``None`` when there is no
    launcher this installer wrote."""
    vbs = home / "gateway-service" / f"{_w()._sanitize_filename(task_name)}.vbs"
    try:
        configured, argv = _vbs_identity(launcher_text(read_definition(vbs)))
    except (OSError, ValueError):
        return None
    return vbs, configured, argv[0] if argv else None


def _cannot_start(program: str) -> bool:
    """Whether a sign-in start of a launcher running ``program`` can never reach the gateway: a program
    inside a package (no identity at sign-in), or this install's alias while it is turned off."""
    return is_packaged_program(program) or is_own_alias(program) and not alias_present(program)


def launcher_blocked(home: Path, task_name: str) -> bool:
    """Whether ``home``'s launcher runs a program a sign-in start cannot (see ``_cannot_start``)."""
    found = _launcher_identity(home, task_name)
    return found is not None and found[2] is not None and _cannot_start(found[2])


def autostart_problem() -> str | None:
    """Why this Store install's sign-in auto-start cannot start the gateway, or ``None`` (also off a
    Store install). ``hermes gateway status`` prints it instead of a healthy auto-start.

    Judged by the program the installed launcher runs: a script install's working launcher in the
    shared home is fine whatever this install's alias does. Without a launcher of this installer's,
    the question is only whether one could be written.
    """
    python = _python()
    if not is_packaged_program(python):
        return None
    w = _w()
    found = _launcher_identity(w._hermes_home(), w.get_task_name())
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
            "Repair: hermes gateway install (opening the desktop app repairs it too)")


def _needs_repair(program: str) -> bool:
    """Whether a launcher running ``program`` is this install's to re-render.

    A Store install re-renders only its own launchers: a program inside a package never starts at
    sign-in (#154335) and a package update deletes the versioned folder it names (#150448). A launcher
    running this install's alias starts, but its ``VIRTUAL_ENV`` and ``PYTHONPATH`` name the versioned
    folder too, which the next update deletes (#172497); rendering it compares the bytes, so a current
    one is left as it is, and with the alias off nothing is written. A script install sharing the home
    keeps its own launcher for its own ``hermes update``, working or not. Elsewhere the rule is
    unchanged: an interpreter that no longer exists.
    """
    if is_packaged_program(_python()):
        return is_packaged_program(program) or is_own_alias(program)
    path = Path(program)
    try:
        return path.is_absolute() and not path.exists()
    except OSError:  # Path.exists() raises on access denied before Python 3.13: not provably dead
        return False


def refresh_dead_launcher(home: Path, task_name: str) -> bool:
    """Re-render ``home``'s launcher when its program can never start the gateway, or on a Store install
    when it runs this install's alias but differs from what this install renders (an update replaced the
    versioned folder its ``VIRTUAL_ENV`` and ``PYTHONPATH`` name); True if rewritten.

    A Store install has no ``hermes update`` to re-render it, so ensure does. Only a launcher this
    installer wrote for ``home`` is touched, and only its files: the task and the Startup entry
    already point at them. With the alias off the launcher is left as it is: nothing could replace
    it with one that runs.
    """
    found = _launcher_identity(home, task_name)
    if found is None or found[2] is None or not _needs_repair(found[2]):
        return False
    vbs, configured, program = found
    try:
        if os.path.normcase(str(Path(configured).resolve())) != os.path.normcase(str(home.resolve())):
            return False
    except OSError:  # an unreadable home cannot be proved to be ``home``: discovery must keep going
        return False
    w = _w()
    try:
        # The installed spelling, which the gate proved is ``home``: ensure passes a resolved, normcased home.
        rendered = w._render_launchers(w._launcher_settings(Path(configured)), vbs.with_suffix(".cmd"))
    except AliasUnavailable as exc:
        logger.warning("Kept the gateway launcher %s: %s", vbs, exc)
        return False
    rewritten = False
    # One file at a time: the task and the Startup entry run the .vbs, so a broken .cmd helper must not
    # hold its repair back, and no failure here may stop discovery from querying the task.
    for path, content, encoding in rendered:
        try:
            if not path.exists() or path.read_bytes() != content.encode(encoding):
                w._write_launcher_scripts([(path, content, encoding)])
                rewritten = True
        except OSError:
            logger.warning("Could not re-render the gateway launcher %s", path, exc_info=True)
    if rewritten:
        logger.info("Re-rendered the gateway launcher %s (it ran %s) for this install", vbs, program)
    return rewritten


def task_launcher_script() -> Path:
    """The launcher an automatic repair of the task or the Startup entry points them at.

    Normally re-rendered for this install. On a Store install, a working launcher that runs another
    install's program (a script install sharing the home) is kept as it is: automatic paths never
    take auto-start over from it, only an explicit ``hermes gateway install`` does.
    """
    w = _w()
    if is_packaged_program(_python()):
        found = _launcher_identity(w._hermes_home(), w.get_task_name())
        if found:
            program = found[2]
            if program and not _cannot_start(program) and not is_own_alias(program) and _exists(program):
                return found[0].with_suffix(".cmd")
    return w._write_task_script()


def _exists(program: str) -> bool:
    try:
        return Path(program).is_file()
    except OSError:  # access denied before Python 3.13: not provably runnable
        return False
