"""Real pointer input for the native macOS main desktop, used only while a person holds control.

Synthetic per-app clicks do not reach every app window (Electron and other custom views ignore
them), so a person taking over the main desktop gets the Mac's own pointer instead: it moves,
presses, drags and scrolls exactly as a local mouse would. Requires the macOS "post events"
permission for the gateway process; ``available()`` reports it and callers fall back otherwise.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import time

_HID_TAP = 0                      # kCGHIDEventTap
_CLICK_STATE = 1                  # kCGMouseEventClickState
_SCROLL_LINE = 1                  # kCGScrollEventUnitLine
_DOWN = {1: 1, 4: 3, 2: 25}       # RFB button bit -> kCGEvent*MouseDown
_UP = {1: 2, 4: 4, 2: 26}
_DRAG = {1: 6, 4: 7, 2: 27}
_CG_BUTTON = {1: 0, 4: 1, 2: 2}   # kCGMouseButtonLeft / Right / Center
_MOVED = 5


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("origin", _Point), ("size", _Point)]


_cg = _cf = None


def _lib():
    global _cg, _cf
    if _cg is None or _cf is None:
        cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
        cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        cg.CGPreflightPostEventAccess.restype = ctypes.c_bool
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayBounds.restype, cg.CGDisplayBounds.argtypes = _Rect, [ctypes.c_uint32]
        cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
        cg.CGEventCreateMouseEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, _Point, ctypes.c_uint32]
        cg.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
        # The non-variadic variant: variadic C calls are not ABI-safe through ctypes on arm64.
        cg.CGEventCreateScrollWheelEvent2.restype = ctypes.c_void_p
        cg.CGEventCreateScrollWheelEvent2.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                                      ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        _cg, _cf = cg, cf
        return cg, cf
    return _cg, _cf


def available() -> bool:
    try:
        return bool(_lib()[0].CGPreflightPostEventAccess())
    except (OSError, AttributeError):
        return False


def screen_point(nx: float, ny: float) -> _Point:
    """Normalised 0..1 main-display position -> global screen points."""
    cg, _ = _lib()
    box = cg.CGDisplayBounds(cg.CGMainDisplayID())
    nx, ny = min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0)
    return _Point(box.origin.x + nx * (box.size.x - 1), box.origin.y + ny * (box.size.y - 1))


def _post(event) -> None:
    cg, cf = _lib()
    if not event:
        raise RuntimeError("macOS refused to create the pointer event")
    try:
        cg.CGEventPost(_HID_TAP, event)
    finally:
        cf.CFRelease(event)


class Pointer:
    """Turns RFB pointer masks into the Mac's own mouse events (move, press, drag, release)."""

    def __init__(self):
        self.mask = 0
        self.last_down = None  # (button, x, y, time, count) for click counting

    def reset(self) -> None:
        """Release anything still pressed so a lost connection never leaves a button held down."""
        if self.mask:
            self.update(0, None)

    def update(self, mask: int, at) -> None:
        cg, _ = _lib()
        point = at if at is not None else _current()
        buttons = mask & 7
        changed = buttons ^ (self.mask & 7)
        if not changed:
            held = next((b for b in (1, 4, 2) if buttons & b), None)
            kind = _DRAG[held] if held else _MOVED
            _post(cg.CGEventCreateMouseEvent(None, kind, point, _CG_BUTTON[held] if held else 0))
        for bit in (1, 4, 2):
            if not changed & bit:
                continue
            down = bool(buttons & bit)
            event = cg.CGEventCreateMouseEvent(None, (_DOWN if down else _UP)[bit], point, _CG_BUTTON[bit])
            if event:
                cg.CGEventSetIntegerValueField(event, _CLICK_STATE, self._count(bit, point, down))
            _post(event)
        self.mask = buttons

    def _count(self, bit, point, down) -> int:
        now = time.monotonic()
        last = self.last_down
        if not down:
            return last[4] if last and last[0] == bit else 1
        count = 1
        if last and last[0] == bit and now - last[3] < 0.5 and abs(last[1] - point.x) < 5 and abs(last[2] - point.y) < 5:
            count = min(last[4] + 1, 3)
        self.last_down = (bit, point.x, point.y, now, count)
        return count


def scroll(direction: str, lines: int = 3) -> None:
    cg, _ = _lib()
    dy = {"up": lines, "down": -lines}.get(direction, 0)
    dx = {"left": lines, "right": -lines}.get(direction, 0)
    _post(cg.CGEventCreateScrollWheelEvent2(None, _SCROLL_LINE, 2, dy, dx, 0))


def _current() -> _Point:
    from bots.desktop.native_desktop import pointer_position
    pos = pointer_position() or {"x": 0.5, "y": 0.5}
    return screen_point(pos["x"], pos["y"])


_BUTTON_BITS = {"left": 1, "right": 4, "middle": 2}


def move(nx: float, ny: float) -> None:
    """Move the Mac's pointer to a normalised main-display position."""
    cg, _ = _lib()
    _post(cg.CGEventCreateMouseEvent(None, _MOVED, screen_point(nx, ny), 0))


def click(nx: float, ny: float, button: str = "left", count: int = 1) -> None:
    """A real click at a normalised position; count 2 makes the second click of a double-click."""
    cg, _ = _lib()
    bit = _BUTTON_BITS[button]
    at = screen_point(nx, ny)
    _post(cg.CGEventCreateMouseEvent(None, _MOVED, at, 0))
    for kinds in (_DOWN, _UP):
        event = cg.CGEventCreateMouseEvent(None, kinds[bit], at, _CG_BUTTON[bit])
        if event:
            cg.CGEventSetIntegerValueField(event, _CLICK_STATE, max(1, min(int(count), 3)))
        _post(event)
