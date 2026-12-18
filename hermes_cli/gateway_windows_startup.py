"""The Windows Startup-folder login item: the small ``.vbs`` in the user's Startup folder that runs
``<home>\\gateway-service\\<task>.vbs`` at logon when ``schtasks`` refused to register the task.

That launcher waits for the gateway and quits with its exit code. A gateway asks to be started again
by exiting 75 (``GATEWAY_SERVICE_RESTART_EXIT_CODE``: the loop-liveness watchdog, a lost host lock,
a dependency or runtime change), and systemd, s6 and launchd all relaunch it. The Startup folder has
no supervisor, so the chainer itself is the one: it waits for the launcher and runs it again on 75,
at most :data:`RESTARTS_PER_HOUR` times within an hour of the first restart (#156780). A gateway that exits 75 more
often than that is failing on every start, and the chainer then quits with 75 rather than loop.

An update pauses a gateway through the same exit 75 (``pause-for-update``) and starts it again
itself once the code is swapped, so a restart while the update marker exists would run a gateway
against a half-replaced checkout. The chainer checks for the marker before each relaunch and stops.
"""

from __future__ import annotations

import ntpath
import subprocess
from collections.abc import Callable
from pathlib import Path

#: Relaunches the chainer grants an exit 75 within an hour before it gives up.
RESTARTS_PER_HOUR = 5
#: Pause before each relaunch, so a gateway that exits 75 at once does not spin.
RESTART_DELAY_MS = 15_000


def update_marker_for(target: str | Path) -> str:
    """The ``.hermes-update-in-progress`` marker an update of the home *target* belongs to writes:
    the profile-tree ROOT home (``update_lock.update_marker_path``), since *target* sits in
    ``<home>\\gateway-service`` and a profile home is ``<root>\\profiles\\<name>``."""
    from hermes_cli.update_lock import MARKER_NAME

    home = ntpath.dirname(ntpath.dirname(str(target)))
    parent = ntpath.dirname(home)
    root = ntpath.dirname(parent) if ntpath.basename(parent).lower() == "profiles" else home
    return ntpath.join(root, MARKER_NAME)


def build_startup_launcher(script_path: Path, description: str, quote: Callable[[str], str]) -> str:
    """The Startup-folder ``.vbs`` (CRLF-terminated). Quits silently if the target is gone so a
    stale entry doesn't error on every login."""
    from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE

    target = str(script_path.with_suffix(".vbs"))
    command = subprocess.list2cmdline(["wscript.exe", target])
    lines = [
        f"' {description}",
        "Option Explicit",
        "Dim fso, sh, target, marker, code, restarts, windowStart",
        f"target = {quote(target)}",
        f"marker = {quote(update_marker_for(target))}",
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        "If Not fso.FileExists(target) Then WScript.Quit 0",
        'Set sh = CreateObject("WScript.Shell")',
        "restarts = 0",
        "windowStart = Now",
        "Do",
        # Window style 0, bWaitOnReturn True: the launcher quits with the gateway's (mapped) code.
        f"  code = sh.Run({quote(command)}, 0, True)",
        f"  If code <> {GATEWAY_SERVICE_RESTART_EXIT_CODE} Then Exit Do",
        '  If DateDiff("s", windowStart, Now) >= 3600 Then',
        "    restarts = 0",
        "    windowStart = Now",
        "  End If",
        "  restarts = restarts + 1",
        f"  If restarts > {RESTARTS_PER_HOUR} Then Exit Do",
        f"  WScript.Sleep {RESTART_DELAY_MS}",
        # An update owns the restart (it relaunches after the swap); a removed install has none.
        "  If fso.FileExists(marker) Or Not fso.FileExists(target) Then Exit Do",
        "Loop",
        "WScript.Quit code",
    ]
    return "\r\n".join(lines) + "\r\n"
