"""Foreground approval policy and where a macOS window should sit.

Placement is pure. The survey that feeds it lives in ``macos_display``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

# Input actions whose delivery_mode / bring_to_front actually raises a window.
# set_value ignores delivery kwargs, so it is not in this set.
_FOREGROUND_INPUT = frozenset({
    "click", "double_click", "right_click", "middle_click",
    "drag", "scroll", "type", "key",
})
_POLICIES = frozenset({"ask", "allow", "deny"})
# AX set-position clamps a window's top edge to just under the main menu bar
# (about y=30), including on a display that extends above the main one.
# Place at y>=40 and shrink to what remains (krj56, macOS 27).
MENU_BAR_FLOOR = 40


@dataclass(frozen=True)
class Rect:
    """Rectangle in top-left global pixels (y grows downward)."""

    x: int
    y: int
    w: int
    h: int

    def title_bar_center(self) -> tuple[int, int]:
        """Midpoint of the top edge. That point names the window's display."""
        return (self.x + self.w // 2, self.y)


@dataclass(frozen=True)
class CocoaDisplay:
    """One NSScreen frame. Origin is Cocoa: bottom-left, y grows upward."""

    name: str
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Screen:
    """One display after conversion to the top-left space AX uses."""

    name: str
    frame: Rect


@dataclass(frozen=True)
class DesktopSurvey:
    """What the macOS survey returns. ``window`` is already top-left."""

    displays: tuple[CocoaDisplay, ...]
    cursor: tuple[int, int]
    window: Optional[Rect]
    movable: bool


@dataclass(frozen=True)
class ForegroundVerdict:
    """Handler decision before the shared approval gate.

    ``error`` is a JSON tool result and stops the call. ``resist_bypass``
    asks the gate to prompt even when yolo or ``approvals.mode: off`` is on.
    """

    error: Optional[str] = None
    resist_bypass: bool = False


def computer_use_config() -> dict[str, Any]:
    """The ``computer_use`` block, or ``{}`` when config cannot be read."""
    try:
        from hermes_cli.config import load_config
        block = (load_config() or {}).get("computer_use") or {}
    except Exception:
        logger.debug("computer_use config unreadable", exc_info=True)
        return {}
    return block if isinstance(block, dict) else {}


def foreground_policy(cfg: Optional[dict[str, Any]] = None) -> str:
    """``ask``, ``allow``, or ``deny``. Anything else fails closed to ``ask``."""
    block = computer_use_config() if cfg is None else cfg
    raw = str(block.get("foreground", "ask") or "").strip().lower()
    return raw if raw in _POLICIES else "ask"


def avoid_enabled(cfg: Optional[dict[str, Any]] = None) -> bool:
    """True unless ``computer_use.avoid_active_display`` is explicitly off."""
    block = computer_use_config() if cfg is None else cfg
    if "avoid_active_display" not in block:
        return True
    raw = block.get("avoid_active_display")
    if isinstance(raw, str):
        return raw.strip().lower() not in {"0", "false", "no", "off"}
    return bool(raw)


def preferred_displays(cfg: Optional[dict[str, Any]] = None) -> list[str]:
    """``computer_use.agent_displays`` names, in preference order."""
    block = computer_use_config() if cfg is None else cfg
    raw = block.get("agent_displays") or []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def is_foreground_delivery(action: str, args: dict[str, Any]) -> bool:
    """True when this call raises a window or posts input in the foreground.

    ``delivery_mode`` and ``bring_to_front`` count on input actions.
    ``focus_app`` counts only with ``raise_window``.
    """
    if action in _FOREGROUND_INPUT and (
            args.get("delivery_mode") == "foreground" or args.get("bring_to_front")):
        return True
    return action == "focus_app" and bool(args.get("raise_window"))


def judge_foreground(
    action: str, args: dict[str, Any], *, human_present: bool,
    policy: Optional[str] = None,
) -> ForegroundVerdict:
    """``ask`` prompts even under yolo. ``deny`` refuses. ``allow`` uses the bypass.

    With nobody present (cron, ``hermes -q``, an unattended platform), ``ask``
    refuses instead of falling through to an approve-mode auto-allow.
    """
    if not is_foreground_delivery(action, args):
        return ForegroundVerdict()
    chosen = foreground_policy() if policy is None else policy
    if chosen == "allow":
        return ForegroundVerdict()
    if chosen == "deny":
        return ForegroundVerdict(error=_foreground_error(
            action, "foreground_denied",
            "computer_use.foreground is deny, so this call cannot raise a window "
            "or take focus. Stay on background delivery.",
        ))
    if not human_present:
        return ForegroundVerdict(error=_foreground_error(
            action, "foreground_unattended",
            "computer_use.foreground is ask, and no one is here to approve "
            "raising a window. Stay on background delivery.",
        ))
    return ForegroundVerdict(resist_bypass=True)


def _foreground_error(action: str, code: str, message: str) -> str:
    """JSON tool error for a refused foreground call."""
    return json.dumps({"error": message, "code": code, "action": action})


def primary_height(displays: Sequence[CocoaDisplay]) -> int:
    """Height of the menu-bar display (Cocoa origin 0,0). 0 when unknown."""
    for display in displays:
        if display.x == 0 and display.y == 0:
            return display.h
    return displays[0].h if displays else 0


def cocoa_point_to_top_left(x: int, y: int, primary_h: int) -> tuple[int, int]:
    """Convert one Cocoa bottom-left point to top-left global pixels."""
    return (x, primary_h - y)


def cocoa_display_to_top_left(display: CocoaDisplay, primary_h: int) -> Screen:
    """Convert an NSScreen frame to the top-left space System Events uses."""
    top = primary_h - (display.y + display.h)
    return Screen(display.name, Rect(display.x, top, display.w, display.h))


def plan_move(
    window: Rect, displays: Sequence[Screen], cursor: tuple[int, int],
    preferences: Sequence[str],
) -> Optional[Rect]:
    """Target rect, or None when the window should stay put.

    Display membership uses the title-bar centre. The rect is pinned to
    y>=MENU_BAR_FLOOR and shrunk to the part of the display AX can use.
    """
    if window.w <= 0 or window.h <= 0 or len(displays) < 2:
        return None
    active = _screen_at(displays, cursor[0], cursor[1])
    if active is None:
        return None
    center = window.title_bar_center()
    home = _screen_at(displays, center[0], center[1])
    if home is not None and home is not active:
        return None
    for screen in _preference_order(displays, active, preferences):
        placed = _fit(window, screen.frame)
        if placed is not None and placed != window:
            return placed
    return None


def relocation_for(
    survey: DesktopSurvey, preferences: Sequence[str],
) -> Optional[Rect]:
    """Planned rect for a survey, or None when nothing should move.

    Sheets and Open/Save panels (``movable`` false) are skipped: AX cannot
    reposition them, and the action still proceeds.
    """
    if not survey.movable or survey.window is None:
        return None
    height = primary_height(survey.displays)
    if height <= 0:
        return None
    screens = tuple(cocoa_display_to_top_left(item, height) for item in survey.displays)
    cursor = cocoa_point_to_top_left(survey.cursor[0], survey.cursor[1], height)
    return plan_move(survey.window, screens, cursor, preferences)


def avoid_active_display(
    *, app: str, pid: int, platform: str,
    survey: Optional[Callable[[str, int], Optional[DesktopSurvey]]] = None,
    move: Optional[Callable[[str, int, Rect], None]] = None,
) -> None:
    """Move ``app``'s front window off the cursor's display. Failures return.

    No-op off macOS, when the config flag is off, or when the call has no
    target. A survey or move error is logged and swallowed so the desktop
    action still runs.
    """
    if platform != "darwin" or not avoid_enabled():
        return
    if not app and pid <= 0:
        return
    try:
        from tools.computer_use.macos_display import move_window, survey_desktop
        found = (survey or survey_desktop)(app, pid)
        if found is None:
            return
        target = relocation_for(found, preferred_displays())
        if target is None:
            return
        (move or move_window)(app, pid, target)
    except Exception:
        logger.debug("computer_use display avoidance skipped", exc_info=True)


def _screen_at(displays: Sequence[Screen], x: int, y: int) -> Optional[Screen]:
    """The display containing the point, or None."""
    for screen in displays:
        frame = screen.frame
        if frame.x <= x < frame.x + frame.w and frame.y <= y < frame.y + frame.h:
            return screen
    return None


def _preference_order(
    displays: Sequence[Screen], active: Screen, preferences: Sequence[str],
) -> list[Screen]:
    """Other displays, preferred names first, survey order after that."""
    others = [screen for screen in displays if screen is not active]
    picked: list[Screen] = []
    seen: set[int] = set()
    for want in preferences:
        key = want.casefold()
        for screen in others:
            if id(screen) in seen or screen.name.casefold() != key:
                continue
            picked.append(screen)
            seen.add(id(screen))
            break
    for screen in others:
        if id(screen) not in seen:
            picked.append(screen)
            seen.add(id(screen))
    return picked


def _fit(window: Rect, frame: Rect) -> Optional[Rect]:
    """Pin ``window`` into ``frame`` below the menu-bar clamp. None if no room."""
    y = max(frame.y, MENU_BAR_FLOOR)
    avail_h = frame.y + frame.h - y
    if avail_h < 1 or frame.w < 1:
        return None
    return Rect(frame.x, y, min(window.w, frame.w), min(window.h, avail_h))
