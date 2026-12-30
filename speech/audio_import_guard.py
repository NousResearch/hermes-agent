"""Whether NumPy and PortAudio can be loaded without killing this process.

Loading them runs native code no ``except`` can stop: NumPy's wheel executes instructions an older CPU
lacks (SIGILL), and PortAudio's start-up inside ``import sounddevice`` can abort on a broken Windows audio
driver. A gateway that dies there takes every chat with it, so a child process tries first.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading

CAPTURE = ("numpy", "sounddevice")  # what the local microphone needs; a wake engine needs NumPy only
ENGINE = ("numpy",)
_PROBE_TIMEOUT_SECONDS = 20.0
_lock = threading.Lock()
_verdicts: dict[tuple[str, ...], str] = {}


class AudioImportCrash(ImportError):
    """The audio libraries end the process that loads them, so they were not loaded here."""


def _probe_command() -> list[str]:
    """The interpreter that sees this process's packages."""
    if sys.prefix != sys.base_prefix:
        return [sys.executable, "-I"]
    from pm.environments import committed_venv, project_python, selected_venv, venv_command
    from pm.paths import repo_root

    root = repo_root()
    if committed_venv(root) is not None or project_python(root).is_file():
        return venv_command(root, selected_venv(root), ("-I",))
    return [sys.executable, "-I"]


def _try_in_child(modules: tuple[str, ...]) -> tuple[str, bool]:
    """``(problem, settled)``. An ordinary import error is no problem: the caller's own import raises it.
    A child that never answered may answer next time, so that verdict is not kept."""
    from hermes_cli._subprocess_compat import windows_hide_flags
    from terminal_backends.local import build_subprocess_env

    code = "".join(f"try: import {name}\nexcept Exception: pass\n" for name in modules) + "print('alive')"
    try:
        done = subprocess.run(
            [*_probe_command(), "-c", code], check=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=build_subprocess_env(strip_launch_profile=True),
            timeout=_PROBE_TIMEOUT_SECONDS, creationflags=windows_hide_flags())
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return f"The audio libraries could not be checked ({type(exc).__name__}), so audio stays off. Try again.", False
    if b"alive" in done.stdout:
        return "", True
    return (f"The audio libraries ({', '.join(modules)}) crash on this machine (exit {done.returncode}), so audio "
            "stays off here. An older CPU or a broken audio driver is the usual cause."), True


def audio_import_problem(needed: tuple[str, ...]) -> str:
    """Why importing *needed* would end this process, or ``""``. A child is asked once per installed set."""
    def installed(name: str) -> bool:
        return name in sys.modules or importlib.util.find_spec(name) is not None

    modules = tuple(name for name in needed if installed(name))
    if all(name in sys.modules for name in modules):
        return ""  # nothing installed to load, or already loaded and alive
    with _lock:
        if any(not problem and set(modules) <= set(tried) for tried, problem in _verdicts.items()):
            return ""
        if modules not in _verdicts:
            problem, settled = _try_in_child(modules)
            if not settled:
                return problem
            _verdicts[modules] = problem
        return _verdicts[modules]


def require_safe_audio_import(needed: tuple[str, ...]) -> None:
    """Raise :class:`AudioImportCrash` instead of letting the next import kill this process."""
    if problem := audio_import_problem(needed):
        raise AudioImportCrash(problem)
