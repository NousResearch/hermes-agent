"""The interpreter browser_exec runs the harness in: it holds the harness to the workspace files a person approved,
installs Hermes's screenshot and tab helpers, then runs ``browser_harness.run``.

Two entry points, both called through :func:`bootstrap`:

- :func:`run`, the harness process ``harness_command`` (``tools/browser_use_shot.py``) starts for one call.
- :func:`daemon`, the harness daemon that run spawns on a session's first call. It is a separate interpreter that
  reads the workspace ``.env`` again itself, so it gets the same ``.env`` pin.

This file runs in the harness interpreter, which has no Hermes checkout on sys.path, so it imports nothing from
Hermes. :func:`bootstrap` loads it by absolute path and compiles it from its source: no sys.path lookup (a module in
the cwd cannot stand in for it) and no cached bytecode. Hermes imports it only to call :func:`bootstrap`.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import io
import os
import pathlib
import runpy
import subprocess
import sys
from typing import Callable, Optional

# The approved workspace files, as {file name: sha256 of the bytes shown, or None when absent}
# (``WorkspaceSnapshot.digests()``); None when nobody was shown them.
Pins = Optional[dict[str, Optional[str]]]

_HELPERS_MODULE = "browser_harness_agent_helpers"  # the name browser_harness.helpers imports agent_helpers.py as
_DAEMON_ARGS = ["-m", "browser_harness.daemon"]  # how browser_harness.admin.ensure_daemon starts the daemon


def bootstrap(entry: str, *args: object) -> str:
    """``python -c`` source that loads this file and calls ``entry(*args)``. The arguments are literals in that
    source, so they are fixed before anything the workspace holds is read or run."""
    path = os.path.abspath(__file__)
    return (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('hermes_browser_harness_launcher', {path!r})\n"
        "launcher = importlib.util.module_from_spec(spec)\n"
        "with open(spec.origin, 'rb') as source:\n"
        "    exec(compile(source.read(), spec.origin, 'exec', dont_inherit=True), launcher.__dict__)\n"
        f"launcher.{entry}(*{args!r})\n"
    )


def run(shot_path: str, activate: str, pins: Pins, lease_path: Optional[str] = None,
        lease_epoch: Optional[int] = None, shot_dir: Optional[str] = None, shot_log: Optional[str] = None) -> None:
    """The harness process of one browser_exec call. The harness reads ``agent_helpers.py`` and ``.env`` after it
    starts, so a file swapped after browser_exec's own compare is caught here, on the bytes it actually loads
    (#157913). ``activate`` is an ``ACTIVATE_*`` mode of the screenshot module at ``shot_path``, ``lease_path`` the
    Bot Desktop lease it rechecks and ``lease_epoch`` that lease's epoch when the call began; ``shot_dir`` and
    ``shot_log`` are where that module saves and lists a capture with no path."""
    read: set[str] = set()
    as_approved = _approval_check(pins, read)
    _helpers_from_source(as_approved, lambda: _require_read(pins, read))
    if pins is not None:
        _pin_env(as_approved, harness_only=True)
        _pin_daemon(pins)
    spec = importlib.util.spec_from_file_location("hermes_browser_use_shot", shot_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the screenshot helpers from {shot_path}")
    shot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shot)
    import browser_harness.helpers
    import browser_harness.admin
    _require_read(pins, read)
    shot.install(browser_harness.helpers, activate=activate, lease_path=lease_path, lease_epoch=lease_epoch,
                 shot_dir=shot_dir, shot_log=shot_log)
    runpy.run_module("browser_harness.run", run_name="__main__", alter_sys=True)


def daemon(pins: dict[str, Optional[str]]) -> None:
    """The harness daemon :func:`run` spawned: it reads the workspace ``.env`` at import, as the approved bytes or
    not at all. Everything else about it is the harness's own ``python -m browser_harness.daemon``."""
    _pin_env(_approval_check(pins, set()), harness_only=False)
    runpy.run_module("browser_harness.daemon", run_name="__main__", alter_sys=True)


def _approval_check(pins: Pins, read: set[str]) -> Callable[[str, bytes], bytes]:
    """The check each loaded file's bytes go through; it adds the file's name to ``read``."""
    def as_approved(name: str, data: bytes) -> bytes:
        if pins is not None and hashlib.sha256(data).hexdigest() != pins[name]:
            sys.exit(f"browser_exec was not run: the workspace {name} the harness read is not the one that was "
                     "approved. Retry to be asked again.")
        read.add(name)
        return data
    return as_approved


def _require_read(pins: Pins, read: set[str]) -> None:
    """The harness skips a workspace file that is gone when it looks, so a file deleted after browser_exec's own
    compare would leave the run without what was approved: every file approved as present must have been read."""
    for name, digest in (pins or {}).items():
        if digest is not None and name not in read:
            sys.exit(f"browser_exec was not run: the workspace {name} that was approved is gone. Retry to be asked "
                     "again.")


def _helpers_from_source(as_approved: Callable[[str, bytes], bytes], all_read: Callable[[], None]) -> None:
    """The workspace agent_helpers.py runs from its source as approved, never from a .pyc planted beside it, and
    only after ``all_read`` passes: the harness loads .env before the helpers, so they never run without it."""
    get_code = importlib.machinery.SourceFileLoader.get_code

    def helpers_get_code(self, fullname):
        if fullname != _HELPERS_MODULE:
            return get_code(self, fullname)
        source = as_approved("agent_helpers.py", self.get_data(self.path))
        all_read()
        return compile(source, self.path, "exec", dont_inherit=True)
    importlib.machinery.SourceFileLoader.get_code = helpers_get_code


def _decode(data: bytes, encoding=None, errors=None, newline=None) -> str:
    """``data`` as ``Path.read_text`` decodes a file (locale default encoding, universal newlines)."""
    return io.TextIOWrapper(io.BytesIO(data), encoding=encoding, errors=errors, newline=newline).read()


def _harness_caller(frame_globals: dict) -> bool:
    name = frame_globals.get("__name__", "")
    return name == "browser_harness" or name.startswith("browser_harness.")


def _pin_env(as_approved: Callable[[str, bytes], bytes], harness_only: bool) -> None:
    """Each harness module that loads the workspace .env reads it (``Path.read_text``, then one line at a time) when
    it is first imported, and some are imported lazily mid-run (admin's ``from .daemon import``). So for the whole
    process the workspace .env reads as the bytes checked on its first read, never the disk again; any other file
    reads as is. The harness resolves its workspace again on each read, so the workspace is both the one resolved here
    and the one it resolves now: a workspace directory replaced by a symlink mid-run still reads as approved. The
    arguments pass on untouched: ``read_text`` takes ``newline`` only from Python 3.13.

    ``harness_only``: only reads made from a ``browser_harness`` module are held; the approved code (which runs as
    ``__main__``, in browser_harness.run's globals) and its helpers read the disk. The daemon runs no approved code
    and runs its own module as ``__main__``, so there every read is held."""
    from browser_harness import paths

    read_text = pathlib.Path.read_text
    workspace = os.path.realpath(paths.workspace_dir())
    approved: list[bytes] = []

    def env_as_approved(self, *args, **kwargs):
        if (self.name != ".env" or (harness_only and not _harness_caller(sys._getframe(1).f_globals))
                or os.path.realpath(self.parent) not in (workspace, os.path.realpath(paths.workspace_dir()))):
            return read_text(self, *args, **kwargs)
        if not approved:
            approved.append(as_approved(".env", self.read_bytes()))
        return _decode(approved[0], *args, **kwargs)
    pathlib.Path.read_text = env_as_approved


def _pin_daemon(pins: dict[str, Optional[str]]) -> None:
    """Start the harness daemon through :func:`daemon`, holding it to the approved ``.env`` too. The harness spawns
    it as ``[sys.executable, "-m", "browser_harness.daemon"]`` (``admin.ensure_daemon``); the argv keeps that tail,
    which Hermes's ``_own_harness_daemon`` and the harness's own pid checks identify the daemon by."""
    source = bootstrap("daemon", {".env": pins[".env"]})

    class PinnedDaemonPopen(subprocess.Popen):
        def __init__(self, args, *rest, **kwargs):
            if isinstance(args, (list, tuple)) and list(args[1:]) == _DAEMON_ARGS:
                args = [args[0], "-c", source, *_DAEMON_ARGS]
            super().__init__(args, *rest, **kwargs)
    subprocess.Popen = PinnedDaemonPopen  # ty: ignore[invalid-assignment]  # a Popen subclass stands in for Popen
