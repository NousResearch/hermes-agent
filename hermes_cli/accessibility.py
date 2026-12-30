"""Reduced-motion resolution for the CLI and TUI.

Screen readers re-announce every repaint, so a braille spinner or a rotating verb turns into a
stream of noise (#26689). ``display.reduced_motion: true|false`` in config.yaml decides; when it is
unset, a bounded one-shot probe for an active screen reader does.

The probe is bounded (``_PROBE_TIMEOUT_S``) and never raises: an unanswered or unavailable probe
means "no reader", never a stalled startup.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from functools import lru_cache

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_S = 0.45
_SPI_GETSCREENREADER = 0x0046
STATIC_BUSY_GLYPH = "•"


def _run_probe(argv: list[str]) -> str:
    """Stdout of a short-lived probe command, ``""`` on any failure or timeout."""
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=_PROBE_TIMEOUT_S,
            stdin=subprocess.DEVNULL, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def _windows_screen_reader() -> bool:
    import ctypes

    flag = ctypes.c_int(0)
    ok = ctypes.windll.user32.SystemParametersInfoW(  # ty: ignore[missing-attribute]
        _SPI_GETSCREENREADER, 0, ctypes.byref(flag), 0)
    return bool(ok) and bool(flag.value)


def _macos_screen_reader() -> bool:
    # VoiceOver mirrors its on/off state into this preference key.
    out = _run_probe(["defaults", "read", "com.apple.universalaccess", "voiceOverOnOffKey"])
    return out.strip() == "1"


def _linux_screen_reader() -> bool:
    # Not AT-SPI's ScreenReaderEnabled: the computer-use driver turns that flag on so that apps expose
    # their accessibility tree, and it stays on with no reader running.
    uid = str(os.getuid())  # windows-footgun: ok — Linux branch only
    return bool(_run_probe(["pgrep", "-x", "-u", uid, "orca"]).strip())


def screen_reader_active() -> bool:
    """True when the host reports an active screen reader (never raises)."""
    try:
        if sys.platform == "win32":
            return _windows_screen_reader()
        if sys.platform == "darwin":
            return _macos_screen_reader()
        if sys.platform.startswith("linux"):
            return _linux_screen_reader()
    except Exception:
        logger.debug("screen reader probe failed", exc_info=True)
    return False


@lru_cache(maxsize=1)
def reduced_motion_enabled() -> bool:
    """``display.reduced_motion`` when set, else the screen-reader probe.

    Cached per process (spinner repaints ask ten times a second): a launch-time decision, like the TUI's.
    """
    try:
        from hermes_cli.config import load_config_readonly

        configured = ((load_config_readonly() or {}).get("display") or {}).get("reduced_motion")
    except Exception:
        logger.debug("display config unreadable; reduced motion falls back to the probe", exc_info=True)
        configured = None
    if isinstance(configured, bool):
        return configured
    if screen_reader_active():
        logger.info("Screen reader detected: animations off (display.reduced_motion: false overrides).")
        return True
    return False


def spinner_frame(frames: Sequence[str]) -> str:
    """The frame a repainting CLI spinner shows now: ten a second, or one static glyph under reduced motion."""
    if reduced_motion_enabled():
        return STATIC_BUSY_GLYPH
    return frames[int(time.monotonic() * 10) % len(frames)]
