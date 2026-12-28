"""The desktop size of a gateway-hosted Bot Desktop screen while a human holds it: fitted to their view, and given
back when control returns to the agent.

The Screen pane asks the VNC server for its own size (noVNC's SetDesktopSize) while its viewer holds the lease; the
bridge lets that message through from the holder only (``rfb_filter``) and calls :func:`prepare` first, which records
the desktop's size before the first resize of a takeover (``restore-size.json``, with the display it was taken on).
:func:`restore` gives it back when the lease next returns to the agent, so the agent never resumes on a phone-sized
desktop, and nothing depends on the viewer still being connected then. The record is on disk and a lease key is the
profile's home, so a gateway restarted mid-takeover gives the size back too; the runtime drops the record with the
screen it belongs to.

A screen hosted in the terminal backend's sandbox is not resized from here: its display is not this host's.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

from bots.desktop import lease as _lease
from bots.desktop import xrandr_modes

logger = logging.getLogger(__name__)

RESTORE_FILE = "restore-size.json"
_LOCAL_DISPLAY = re.compile(r"^:\d{1,4}$")

_lock = threading.Lock()
_watch: list[Callable[[], None]] = []


def _published(sd: Path) -> tuple[str, Optional[str]] | None:
    """DISPLAY and XAUTHORITY the running screen published, when it is a local X display."""
    try:
        lines = (sd / "env").read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    env = dict(line.split("=", 1) for line in lines if "=" in line)
    display = env.get("DISPLAY", "")
    return (display, env.get("XAUTHORITY") or None) if _LOCAL_DISPLAY.match(display) else None


def _write_private(path: Path, data: dict[str, object]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data))


def prepare(profile_home: str) -> None:
    """Before the holder's SetDesktopSize messages reach the VNC server: remember the size to give back (once per
    takeover)."""
    sd = Path(profile_home) / "bot-desktop"
    record = sd / RESTORE_FILE
    published = _published(sd)
    if published is None or record.exists():
        return
    env = xrandr_modes.xenv(*published, base=dict(os.environ))
    if (layout := xrandr_modes.layout_of(env)) is not None:
        width, height = layout.current
        _write_private(record, {"width": width, "height": height, "display": published[0], "xauthority": published[1]})


def restore(profile_home: str) -> None:
    """Give the display the size recorded at the takeover, if any, and forget it either way."""
    record = Path(profile_home) / "bot-desktop" / RESTORE_FILE
    try:
        saved = json.loads(record.read_text(encoding="utf-8-sig"))
        width, height, display = int(saved["width"]), int(saved["height"]), str(saved["display"])
        xauthority = saved.get("xauthority") or None
    except FileNotFoundError:
        return
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        record.unlink(missing_ok=True)
        return
    try:
        if _LOCAL_DISPLAY.match(display) and xrandr_modes.set_size(
                xrandr_modes.xenv(display, xauthority, base=dict(os.environ)), width, height):
            logger.info("Bot Desktop screen of %s: gave %s its %dx%d back", profile_home, display, width, height)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        # The display may be gone (a stopped Xvnc): there is nothing left to give the size back to.
        logger.warning("Bot Desktop screen of %s: could not give %s its %dx%d back: %s", profile_home, display, width,
                       height, exc)
    finally:
        record.unlink(missing_ok=True)


def watch() -> None:
    """Give every screen of this process its size back when its lease next returns to the agent. One lease listener
    per process, for every profile: a lease key is the profile's home, where the record lives. Idempotent; the
    viewer bridge calls it for each viewer, so a gateway restarted mid-takeover still gives the size back."""
    with _lock:
        if not _watch:
            _watch.append(_lease.on_change(_on_lease))


def _on_lease(key: str, lease: _lease.Lease) -> None:
    if lease.holder != _lease.AGENT or not (Path(key) / "bot-desktop" / RESTORE_FILE).exists():
        return
    # Off the caller's thread: lease transitions are made on the event loop, and xrandr takes a moment. The thread
    # needs no profile scope: restore() works on the home path it is given and the display the record names.
    # health: allow HX012 -- restore() takes its profile home explicitly; no ContextVar is read
    threading.Thread(target=restore, args=(key,), name="bot-desktop-size", daemon=True).start()
