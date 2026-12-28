"""Desktop size changes for a Bot Desktop screen, through ``xrandr`` on the display itself.

The Screen fits the desktop to the view of the person holding control (noVNC's SetDesktopSize, which the bridge
lets through only from the lease holder; Xvnc makes the mode it needs) and gives the size back when control returns
to the agent, so the agent never resumes on a phone-sized desktop. Giving it back needs the display directly:
:func:`set_size` switches the output to a mode of the recorded size, adding one (:func:`ensure_mode`) when the output
has none any more, and the VNC server tells every viewer the new size.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger(__name__)

MODE_PREFIX = "hermes-"
_TIMEOUT_S = 5.0

_SCREEN = re.compile(r"^Screen \d+: minimum (\d+) x (\d+), current (\d+) x (\d+), maximum (\d+) x (\d+)")
_OUTPUT = re.compile(r"^(\S+) connected\b")
_MODE = re.compile(r"^\s+(\S+)\s+(.*)$")
_SIZE_NAME = re.compile(r"(?:^|-)(\d+)x(\d+)$")

Runner = Callable[[list[str], dict[str, str]], str]


@dataclass
class Layout:
    """What ``xrandr --current`` says about the first connected output and the screen's size limits."""

    output: str
    current: tuple[int, int]
    minimum: tuple[int, int]
    maximum: tuple[int, int]
    modes: list[str] = field(default_factory=list)
    active: Optional[str] = None


def parse(text: str) -> Optional[Layout]:
    """The first connected output of ``xrandr --current`` output, or None when there is none."""
    screen = None
    layout: Optional[Layout] = None
    for line in text.splitlines():
        if screen is None and (m := _SCREEN.match(line)):
            screen = tuple(int(v) for v in m.groups())
            continue
        if layout is None:
            if screen is not None and (m := _OUTPUT.match(line)):
                layout = Layout(output=m.group(1), minimum=(screen[0], screen[1]), current=(screen[2], screen[3]),
                                maximum=(screen[4], screen[5]))
            continue
        if not (m := _MODE.match(line)):
            break  # the next output: this one's modes are done
        layout.modes.append(m.group(1))
        if "*" in m.group(2):
            layout.active = m.group(1)
    return layout


def mode_for(layout: Layout, width: int, height: int) -> Optional[str]:
    """A mode of the output named for ``width``x``height`` (``1920x1080``, ``selkies-1716x566``, ``hermes-412x846``)."""
    for name in layout.modes:
        if (m := _SIZE_NAME.search(name)) and (int(m.group(1)), int(m.group(2))) == (width, height):
            return name
    return None


def modeline(width: int, height: int) -> list[str]:
    """A 60 Hz reduced-blanking modeline: a virtual display ignores timings, so any consistent set will do."""
    htotal, vtotal = width + 160, height + 23
    clock = f"{htotal * vtotal * 60 / 1_000_000:.2f}"
    return [clock, str(width), str(width + 48), str(width + 80), str(htotal),
            str(height), str(height + 3), str(height + 8), str(vtotal), "-hsync", "+vsync"]


def _run(argv: list[str], env: dict[str, str]) -> str:
    done = subprocess.run(argv, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=_TIMEOUT_S, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(argv[:3])}: {(done.stderr or done.stdout).strip()[:200]}")
    return done.stdout


def xenv(display: str, xauthority: Optional[str], base: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = {k: v for k, v in (base or {}).items() if k in ("PATH", "HOME", "LANG")}
    env.setdefault("PATH", "/usr/bin:/bin")
    env["DISPLAY"] = display
    if xauthority:
        env["XAUTHORITY"] = xauthority
    return env


def layout_of(env: dict[str, str], run: Runner = _run) -> Optional[Layout]:
    return parse(run(["xrandr", "--current"], env))


def ensure_mode(env: dict[str, str], width: int, height: int, run: Runner = _run) -> Optional[str]:
    """The name of a mode of ``width``x``height`` on the display's output, added when missing; None when the size is
    outside what the screen allows (the VNC server then refuses the resize itself). Modes this module added earlier
    that are neither active nor wanted now are removed, so a session of resizes leaves no trail."""
    layout = layout_of(env, run)
    if layout is None:
        raise RuntimeError("the display has no connected output")
    if not (layout.minimum[0] <= width <= layout.maximum[0] and layout.minimum[1] <= height <= layout.maximum[1]):
        return None
    name = mode_for(layout, width, height)
    for stale in [m for m in layout.modes if m.startswith(MODE_PREFIX) and m not in (name, layout.active)]:
        try:
            run(["xrandr", "--delmode", layout.output, stale], env)
            run(["xrandr", "--rmmode", stale], env)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            logger.debug("bot-desktop resize: could not remove mode %s: %s", stale, exc)
    if name is not None:
        return name
    name = f"{MODE_PREFIX}{width}x{height}"
    try:
        run(["xrandr", "--newmode", name, *modeline(width, height)], env)
    except RuntimeError as exc:
        # Left over from an earlier session without being on the output: adding it below is all that is missing.
        logger.debug("bot-desktop resize: --newmode %s: %s", name, exc)
    run(["xrandr", "--addmode", layout.output, name], env)
    return name


def set_size(env: dict[str, str], width: int, height: int, run: Runner = _run) -> bool:
    """Switch the display to ``width``x``height``. False when the screen cannot take that size."""
    name = ensure_mode(env, width, height, run)
    if name is None:
        return False
    layout = layout_of(env, run)
    if layout is None:
        return False
    if layout.current != (width, height):
        run(["xrandr", "--output", layout.output, "--mode", name], env)
    return True
