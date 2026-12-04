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
import logging
import ntpath
import os
from pathlib import Path

from hermes_platform.resolver.windows_package import (
    alias_present,
    alias_starts_package,
    app_execution_alias_candidates,
    package_family_name,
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
    from pm.environments import own_cli_command_name

    return own_cli_command_name()


def alias_candidates(python_exe: str) -> list[str]:
    """The alias paths a sign-in launcher may run for the package ``python_exe`` belongs to, in the
    order the launcher prefers them; empty off a Store install."""
    full_name = package_full_name(python_exe, os.environ)
    return app_execution_alias_candidates(_alias_name(), full_name, os.environ) if full_name else []


def _usable_alias(path: str, python_exe: str) -> bool:
    """Whether ``path`` is an alias Windows will start this package through (``python_exe`` names it)."""
    full_name = package_full_name(python_exe, os.environ)
    return (full_name is not None and alias_present(path)
            and alias_starts_package(path, package_family_name(full_name)))


def alias_unavailable_message() -> str:
    return (f"Windows starts this Microsoft Store install at sign-in only through its app execution alias, "
            f"and the alias is turned off. Turn on Settings > Apps > Advanced app settings > "
            f"App execution aliases > Hermes ({_alias_name()}.exe). Until then, the gateway starts when "
            f"you open the Hermes desktop app.")


@dataclass(frozen=True)
class LogonProgram:
    """The program a sign-in launcher runs, ahead of ``[--profile X] gateway run``."""

    argv: tuple[str, ...]


def logon_program(python_exe: str) -> LogonProgram:
    """``python -m hermes_cli.main`` off a Store install; on one, the package's alias. Raises
    :class:`AliasUnavailable` when no alias is there: a launcher that cannot run is never written."""
    if not is_packaged_program(python_exe):
        return LogonProgram((python_exe, "-m", "hermes_cli.main"))
    present = next((path for path in alias_candidates(python_exe) if _usable_alias(path, python_exe)), None)
    if present is None:
        raise AliasUnavailable(alias_unavailable_message())
    return LogonProgram((present,))


def is_own_alias(executable: str) -> bool:
    """Whether ``executable`` is one of this Store install's own alias paths (``alias_candidates`` of
    the interpreter the launchers are rendered for); always False off a Store install."""
    key = ntpath.normcase(ntpath.normpath(executable))
    return any(key == ntpath.normcase(ntpath.normpath(path)) for path in alias_candidates(_python()))


def refresh_dead_launcher(home: Path, task_name: str) -> bool:
    """Re-render ``home``'s launcher when the interpreter it runs no longer exists; True if rewritten.

    A Store update replaces the versioned payload folder that interpreter lived in, and a Store
    install has no ``hermes update`` to re-render it, so the task and the Startup entry kept running a
    dead launcher (#150448). Only a launcher this installer wrote for ``home`` is touched, and only
    its files: the task and the Startup entry already point at them.
    """
    from hermes_cli.gateway_runtime_service_identity import _vbs_identity, launcher_text, read_definition

    w = _w()
    vbs = home / "gateway-service" / f"{w._sanitize_filename(task_name)}.vbs"
    try:
        configured, argv = _vbs_identity(launcher_text(read_definition(vbs)))
    except (OSError, ValueError):
        return False
    interpreter = Path(argv[0]) if argv else None
    try:
        if (interpreter is None or not interpreter.is_absolute() or interpreter.exists()
                or os.path.normcase(str(Path(configured).resolve())) != os.path.normcase(str(home.resolve()))):
            return False
    except OSError:  # Path.exists() raises on access denied before Python 3.13: not provably dead
        return False
    try:
        # The installed spelling, which the gate proved is ``home``: ensure passes a resolved, normcased home.
        rendered = w._render_launchers(w._launcher_settings(Path(configured)), vbs.with_suffix(".cmd"))
    except AliasUnavailable as exc:  # nothing could replace it with a launcher that runs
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
        logger.info("Re-rendered the gateway launcher %s: its interpreter %s no longer exists", vbs, interpreter)
    return rewritten
