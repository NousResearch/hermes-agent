"""The gateway's sign-in launcher on a Microsoft Store (MSIX) install.

A Store install runs from a versioned folder under ``WindowsApps`` that every package update
replaces, and it has no ``hermes update`` to re-render the launcher afterwards, so the launcher
repair that runs on the next ensure lives here.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _w():
    from hermes_cli import gateway_windows  # facade binding is the seam for tests

    return gateway_windows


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
    rewritten = False
    # One file at a time: the task and the Startup entry run the .vbs, so a broken .cmd helper must not
    # hold its repair back, and no failure here may stop discovery from querying the task.
    # The installed spelling, which the gate proved is ``home``: ensure passes a resolved, normcased home.
    for path, content, encoding in w._render_launchers(w._launcher_settings(Path(configured)), vbs.with_suffix(".cmd")):
        try:
            if not path.exists() or path.read_bytes() != content.encode(encoding):
                w._write_launcher_scripts([(path, content, encoding)])
                rewritten = True
        except OSError:
            logger.warning("Could not re-render the gateway launcher %s", path, exc_info=True)
    if rewritten:
        logger.info("Re-rendered the gateway launcher %s: its interpreter %s no longer exists", vbs, interpreter)
    return rewritten
