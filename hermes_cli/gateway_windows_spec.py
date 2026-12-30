"""Render and inspect Windows ``.launcher.json`` specs and exec actions."""

from __future__ import annotations

import contextlib
import json
import ntpath
from pathlib import Path

from hermes_cli.gateway_windows_launcher import (
    DEFAULT_RESTART_DELAY_MS,
    DEFAULT_UPDATE_POLL_MS,
    LAUNCHER_SUFFIX,
    task_base_path,
)


def _w():
    from hermes_cli import gateway_windows  # facade binding is the seam for tests

    return gateway_windows


def launcher_spec_path(script_path: Path) -> Path:
    """``<task>.launcher.json`` beside ``script_path`` (preserving Windows spellings on POSIX hosts)."""
    return Path(task_base_path(str(script_path)) + LAUNCHER_SUFFIX)


def gui_python_for(python_exe: str) -> str:
    """Return the sibling ``pythonw.exe`` path beside ``python_exe``, preserving slash convention."""
    head, _tail = ntpath.split(python_exe)
    if not head:
        return "pythonw.exe"
    sep = "/" if ("/" in head and "\\" not in head) else "\\"
    trimmed = head.rstrip("/").rstrip("\\")
    return f"{trimmed}{sep}pythonw.exe"


def launcher_script_path() -> str:
    w = _w()
    root = w._preserve_hermes_home_path(Path(w.project_root_str()))
    sep = "/" if ("/" in root and "\\" not in root) else "\\"
    trimmed = root.rstrip("/").rstrip("\\")
    return f"{trimmed}{sep}hermes_cli{sep}gateway_windows_launcher.py"


def build_gateway_launcher_spec(python_path: str, working_dir: str, hermes_home: str, profile_arg: str) -> str:
    """Build the UTF-8 ``.launcher.json`` spec read by ``gateway_windows_launcher.py``.

    The Scheduled Task and Startup ``.lnk`` invoke a GUI-subsystem host (``pythonw.exe -I`` on
    unpackaged installs, or the per-package ``hermes-gateway.exe`` alias on MSIX) so the parent
    owns no console (no logon ``CTRL_CLOSE_EVENT``, #45599). That launcher spawns console
    ``python.exe`` (or packaged sibling ``hermes*.exe``) with ``CREATE_NO_WINDOW`` so descendants
    inherit one hidden console without flashing (#54220/#56747) and stdio remains valid (#71671).
    """
    from hermes_cli import gateway_windows_startup as startup_mod

    w = _w()
    python_exe_path, venv_dir, extra_pythonpath = w._resolve_detached_python(python_path)
    program = w.logon_program(python_exe_path)
    env: dict[str, str] = {"HERMES_HOME": hermes_home, **dict(w._GATEWAY_ENV)}
    if program.requires:
        # Packaged launchers configure sys.path inside launcher_wrapper.py; omit versioned paths.
        pythonpath: list[str] = []
    else:
        env["VIRTUAL_ENV"] = w._preserve_hermes_home_path(venv_dir)
        pythonpath = w._launcher_pythonpath_entries(extra_pythonpath)
    spec: dict[str, object] = {
        "version": 1,
        "hermes_home": hermes_home,
        "working_dir": working_dir,
        "env": env,
        "pythonpath": pythonpath,
        "argv": w._gateway_run_argv(python_exe_path, profile_arg, program.argv),
    }
    if program.requires:
        spec["requires"] = program.requires
    if startup_mod.RESTART_DELAY_MS != DEFAULT_RESTART_DELAY_MS:
        spec["restart_delay_ms"] = int(startup_mod.RESTART_DELAY_MS)
    if startup_mod.UPDATE_POLL_MS != DEFAULT_UPDATE_POLL_MS:
        spec["update_poll_ms"] = int(startup_mod.UPDATE_POLL_MS)
    return json.dumps(spec, indent=2, ensure_ascii=False) + "\n"


def format_exec_action(command: str, spec_str: str, *, packaged: bool, startup: bool) -> tuple[str, str]:
    flag = "--startup " if startup else ""
    parts = [command, spec_str]
    if packaged:
        arguments = f'{flag}"{spec_str}"'
    else:
        launcher_py = launcher_script_path()
        parts.append(launcher_py)
        arguments = f'-I "{launcher_py}" {flag}"{spec_str}"'
    for part in parts:
        if any(ch in part for ch in ('"', "\r", "\n", "\x00")):
            raise ValueError(f"refusing to format launcher argument containing quote or control char: {part!r}")
    return command, arguments


def task_action_for(launcher_path: Path, *, startup: bool = False) -> tuple[str, str]:
    """Return ``(command, arguments)`` for the Scheduled Task XML or Startup ``.lnk``."""
    from hermes_cli.gateway_runtime_service_identity import launcher_spec_identity, read_definition
    from hermes_cli.gateway_windows_store import _needs_repair, is_packaged_program

    spec_path = launcher_spec_path(launcher_path)
    try:
        exists = spec_path.is_file()
    except OSError:
        exists = False
    if exists:
        with contextlib.suppress(OSError, ValueError):
            _configured, argv, requires = launcher_spec_identity(read_definition(spec_path))
            if requires:
                return format_exec_action(requires, str(spec_path), packaged=True, startup=startup)
            # Never pair a preserved unpackaged pythonw.exe with a versioned Store/MSIX
            # gateway_windows_launcher.py that the next package update will delete.
            gui_python = gui_python_for(argv[0]) if argv else None
            if gui_python and not (_needs_repair(argv[0]) or _needs_repair(gui_python)
                                   or is_packaged_program(launcher_script_path())):
                return format_exec_action(gui_python, str(spec_path), packaged=False, startup=startup)
    w = _w()
    python_path, _working_dir, _home, _profile_arg = w._launcher_settings()
    python_exe, _venv_dir, _extra = w._resolve_detached_python(python_path)
    program = w.logon_program(python_exe)
    if program.requires:
        return format_exec_action(program.requires, str(spec_path), packaged=True, startup=startup)
    return format_exec_action(gui_python_for(python_exe), str(spec_path), packaged=False, startup=startup)
