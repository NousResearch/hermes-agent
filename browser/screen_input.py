"""CDP input dispatch and tab actions for the cross-platform browser screen.

Provides lease-gated mouse clicks, drags, wheel scrolling, keyboard events, text insertion,
viewport resizing (with automatic restore on release/disconnect), page reload, and shadow-DOM
focused-field classification over CDP. Keeps a lightweight per-(cdp_url, target_id) pooled CDP
connection so rapid typing, scrolling, and drags avoid a fresh WebSocket handshake per event.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import logging
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from agent.proxy_bypass import loopback_connect_kwargs
from agent.redaction.cdp_path import redact_cdp_url

logger = logging.getLogger(__name__)


class ControlLostError(RuntimeError):
    """Raised when human control moved or expired before/during a CDP input or action."""

MAX_INPUT_EVENTS = 200
_CDP_TIMEOUT_S = 10.0
_POOL_IDLE_TTL_S = 45.0
_MAX_POINTER_STEP_SLEEP_S = 0.1
_MAX_POINTER_BATCH_SLEEP_S = 2.0

# Playwright / DOM key name -> (CDP key, code, windowsVirtualKeyCode, text)
_SPECIAL_KEYS: dict[str, tuple[str, str, int, str]] = {
    "Enter": ("Enter", "Enter", 13, "\r"),
    "Return": ("Enter", "Enter", 13, "\r"),
    "Backspace": ("Backspace", "Backspace", 8, ""),
    "Tab": ("Tab", "Tab", 9, ""),
    "Escape": ("Escape", "Escape", 27, ""),
    "Esc": ("Escape", "Escape", 27, ""),
    "Delete": ("Delete", "Delete", 46, ""),
    "Space": (" ", "Space", 32, " "),
    " ": (" ", "Space", 32, " "),
    "ArrowUp": ("ArrowUp", "ArrowUp", 38, ""),
    "ArrowDown": ("ArrowDown", "ArrowDown", 40, ""),
    "ArrowLeft": ("ArrowLeft", "ArrowLeft", 37, ""),
    "ArrowRight": ("ArrowRight", "ArrowRight", 39, ""),
    "Home": ("Home", "Home", 36, ""),
    "End": ("End", "End", 35, ""),
    "PageUp": ("PageUp", "PageUp", 33, ""),
    "PageDown": ("PageDown", "PageDown", 34, ""),
    "Insert": ("Insert", "Insert", 45, ""),
    "F1": ("F1", "F1", 112, ""),
    "F2": ("F2", "F2", 113, ""),
    "F3": ("F3", "F3", 114, ""),
    "F4": ("F4", "F4", 115, ""),
    "F5": ("F5", "F5", 116, ""),
    "F6": ("F6", "F6", 117, ""),
    "F7": ("F7", "F7", 118, ""),
    "F8": ("F8", "F8", 119, ""),
    "F9": ("F9", "F9", 120, ""),
    "F10": ("F10", "F10", 121, ""),
    "F11": ("F11", "F11", 122, ""),
    "F12": ("F12", "F12", 123, ""),
}

_MODIFIER_BITS: dict[str, int] = {
    "alt": 1,
    "option": 1,
    "control": 2,
    "ctrl": 2,
    "meta": 4,
    "cmd": 4,
    "command": 4,
    "super": 4,
    "shift": 8,
}

_MOUSE_BUTTONS: dict[str, tuple[str, int]] = {
    "left": ("left", 1),
    "right": ("right", 2),
    "middle": ("middle", 4),
}

_FIELD_FOCUS_JS = """(() => {
  let el = document.activeElement;
  while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
  if (!el) return null;
  if (el.isContentEditable || el.tagName === "TEXTAREA") return "text";
  if (el.tagName !== "INPUT") return null;
  if (["button", "checkbox", "color", "file", "hidden", "image", "radio", "range", "reset", "submit"].includes(el.type)) return null;
  const auto = (el.getAttribute("autocomplete") || "").toLowerCase();
  const named = [el.name, el.id, el.placeholder, el.getAttribute("aria-label")].join(" ").toLowerCase();
  if (el.type === "password" || /password/.test(auto)) return "password";
  if (/one-time-code/.test(auto)) return "code";
  const numeric = el.inputMode === "numeric" || el.type === "tel" || el.type === "number";
  const short = el.maxLength > 0 && el.maxLength <= 8;
  const card = /cc-|card|cvv|cvc|csc/.test(auto + named);
  const other = /post|zip|phone|tel|country|user|login|account|member/.test(auto + named);
  if (numeric && !card && (/otp|2fa|mfa|totp|one.?time/.test(named) || (/verif|security|auth|code/.test(named) && (short || !other)))) return "code";
  if (el.type === "email" || /username|email/.test(auto) || /user|login|email/.test(named)) return "username";
  return "text";
})()"""

_VALID_FIELD_KINDS = frozenset({"text", "username", "password", "code"})


def _clamp_coord(value: Any, *, hi: float = 16_384.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if num != num or num in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, min(hi, num))


def _clamp_delta(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if num != num or num in (float("inf"), float("-inf")):
        return 0.0
    return max(-16_384.0, min(16_384.0, num))


def _parse_key_spec(raw: str) -> tuple[str, str, int, str, int]:
    """Parse ``Shift+Tab`` / ``Enter`` / ``a`` / `` `` / ``+`` into ``(key, code, vk, text, modifiers)``."""
    if raw == " ":
        key, code, vk, text = _SPECIAL_KEYS["Space"]
        return (key, code, vk, text, 0)
    if raw == "+":
        return ("+", "", 0, "+", 0)
    text_raw = raw or ""
    if text_raw.endswith("++"):
        parts = [p.strip() for p in text_raw[:-2].split("+") if p.strip()] + ["+"]
    elif text_raw.endswith("+ "):
        parts = [p.strip() for p in text_raw[:-2].split("+") if p.strip()] + ["Space"]
    else:
        parts = [p.strip() for p in text_raw.split("+") if p.strip()]
    if not parts:
        return ("", "", 0, "", 0)
    modifiers = 0
    for token in parts[:-1]:
        modifiers |= _MODIFIER_BITS.get(token.lower(), 0)
    main = parts[-1]
    if main in _SPECIAL_KEYS:
        key, code, vk, text = _SPECIAL_KEYS[main]
        if modifiers & (2 | 4):  # Ctrl/Cmd chord never inserts text
            text = ""
        return (key, code, vk, text, modifiers)
    if len(main) == 1:
        ch = main
        vk = ord(ch.upper()) if ch.isascii() and (ch.isalpha() or ch.isdigit()) else 0
        code = f"Key{ch.upper()}" if ch.isascii() and ch.isalpha() else (f"Digit{ch}" if ch.isascii() and ch.isdigit() else "")
        text = "" if (modifiers & (2 | 4)) else ch
        return (ch, code, vk, text, modifiers)
    return (main, main, 0, "", modifiers)


class _PageChangedStop(Exception):
    """Raised before sending page-directed input when a drained event showed navigation or a dialog."""


class _TargetCDPSession:
    """Single-target flattened CDP WebSocket session with navigation and dialog tracking."""

    def __init__(self, cdp_url: str, target_id: str) -> None:
        self.cdp_url = cdp_url
        self.target_id = target_id
        self.lock = threading.RLock()
        self._ws: Any = None
        self._session_id: Optional[str] = None
        self._next_id = 1
        self.last_used = time.monotonic()
        self.navigated = False
        self.dialog_open = False
        self.detached = False
        self.held_button: Optional[tuple[str, int]] = None

    def _ensure_connected(self) -> None:
        if self._ws is not None and self._session_id and not self.detached:
            return
        self._close_locked()
        from websockets.sync.client import connect

        ws = connect(
            self.cdp_url,
            open_timeout=5.0,
            close_timeout=1.0,
            max_size=16 * 1024 * 1024,
            **loopback_connect_kwargs(self.cdp_url),
        )
        self._ws = ws
        self._next_id = 1
        self.detached = False
        try:
            attach = self._send_locked("Target.attachToTarget", {"targetId": self.target_id, "flatten": True})
            sid = attach.get("sessionId")
            if not isinstance(sid, str) or not sid:
                raise RuntimeError("Target.attachToTarget returned no sessionId")
            self._session_id = sid
            self._send_locked("Page.enable", session_id=sid)
        except BaseException:
            self._close_locked()
            raise

    def _handle_event_locked(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        sid = msg.get("sessionId")
        params = msg.get("params") or {}
        if method == "Target.detachedFromTarget" and params.get("sessionId") == self._session_id:
            self.detached = True
        elif method == "Page.frameNavigated" and sid == self._session_id:
            frame = params.get("frame") or {}
            if not frame.get("parentId"):
                self.navigated = True
        elif method == "Page.javascriptDialogOpening" and sid == self._session_id:
            self.dialog_open = True
        elif method == "Page.javascriptDialogClosed" and sid == self._session_id:
            self.dialog_open = False

    def drain_events_locked(self) -> None:
        """Consume any already-buffered CDP lifecycle events (e.g. ``javascriptDialogClosed``) without blocking."""
        if self._ws is None or self.detached:
            return
        from websockets.exceptions import WebSocketException

        for _ in range(64):
            try:
                raw = self._ws.recv(timeout=0.0)
            except TimeoutError:
                return
            except (ConnectionError, OSError, WebSocketException):
                self._close_locked()
                return
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if isinstance(msg, dict) and "method" in msg:
                self._handle_event_locked(msg)

    def _send_locked(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        *,
        session_id: Optional[str] = None,
        timeout: float = _CDP_TIMEOUT_S,
    ) -> dict[str, Any]:
        if self._ws is None:
            raise ConnectionError("CDP control socket is closed")
        msg_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"id": msg_id, "method": method}
        if params:
            payload["params"] = params
        if session_id:
            payload["sessionId"] = session_id
        self._ws.send(json.dumps(payload))
        was_dialog = self.dialog_open
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"CDP {method} timed out")
            raw = self._ws.recv(timeout=remaining)
            msg = json.loads(raw)
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result") or {}
            if "method" in msg:
                self._handle_event_locked(msg)
                # Chromium withholds the Input.* reply while a native JS dialog is open; return
                # immediately without closing the socket so the caller sees blocked_by_dialog=True
                # and can accept/dismiss via browser.action("dialog").
                if method.startswith("Input.") and not was_dialog and self.dialog_open:
                    return {}

    def call(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        *,
        target_scoped: bool = True,
        timeout: float = _CDP_TIMEOUT_S,
        check_still_holder: Optional[Callable[[], bool]] = None,
        stop_on_page_change: bool = False,
    ) -> dict[str, Any]:
        """Run one CDP command. Reconnects only BEFORE dispatch when a pooled socket is already
        closed/detached, revalidates ownership right before bytes hit the wire, and never retries
        after calling ``ws.send()`` so non-idempotent input cannot be duplicated."""
        from websockets.exceptions import WebSocketException

        with self.lock:
            self.last_used = time.monotonic()
            if check_still_holder is not None and not check_still_holder():
                raise ControlLostError("browser control lost before CDP command")
            reused = self._ws is not None and bool(self._session_id) and not self.detached
            if reused:
                self.drain_events_locked()
                if stop_on_page_change and (self.navigated or self.dialog_open):
                    raise _PageChangedStop()
                ws_state = getattr(self._ws, "state", None)
                state_name = getattr(ws_state, "name", "")
                if self._ws is None or self.detached or (state_name and state_name != "OPEN"):
                    self._close_locked()
                    reused = False
            if not reused:
                self._ensure_connected()
            if check_still_holder is not None and not check_still_holder():
                raise ControlLostError("browser control lost after CDP connect")
            sid = self._session_id if target_scoped else None
            try:
                return self._send_locked(method, params, session_id=sid, timeout=timeout)
            except (ConnectionError, OSError, TimeoutError, WebSocketException):
                self._close_locked()
                raise

    def reset_batch_flags(self) -> None:
        self.navigated = False

    def _close_locked(self) -> None:
        ws, self._ws, self._session_id = self._ws, None, None
        self.detached = False
        self.dialog_open = False
        self.held_button = None
        if ws is not None:
            with contextlib.suppress(Exception):  # health: allow BLE001 -- closing stale socket
                ws.close()

    def close(self) -> None:
        with self.lock:
            self._close_locked()


_pool_lock = threading.Lock()
_sessions: dict[tuple[str, str], _TargetCDPSession] = {}
_sweeper_timer: Optional[threading.Timer] = None
# (home_key, epoch) -> set of (cdp_url, target_id) with active viewport overrides
_epoch_overrides: dict[tuple[str, int], set[tuple[str, str]]] = {}
_epoch_hook_installed = threading.Event()
_override_cleanup_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="browser-override-cleanup",
)


def _schedule_sweeper_locked() -> None:
    global _sweeper_timer
    if _sweeper_timer is not None or not _sessions:
        return
    timer = threading.Timer(_POOL_IDLE_TTL_S, _sweep_idle_sessions)
    timer.daemon = True
    _sweeper_timer = timer
    timer.start()


def _has_active_override_locked(key: tuple[str, str]) -> bool:
    """True while an active human-control epoch holds a viewport override on *key* (closing its
    CDP session early would make Chromium discard ``Emulation.setDeviceMetricsOverride``)."""
    return any(key in targets for targets in _epoch_overrides.values())


def _sweep_idle_sessions() -> None:
    global _sweeper_timer
    now = time.monotonic()
    stale: list[_TargetCDPSession] = []
    override_homes: set[str] = set()
    with _pool_lock:
        _sweeper_timer = None
        override_homes = {home_key for (home_key, _ep) in _epoch_overrides}
        for key in [
            k
            for k, s in _sessions.items()
            if now - s.last_used > _POOL_IDLE_TTL_S and not _has_active_override_locked(k)
        ]:
            stale.append(_sessions.pop(key))
        if _sessions:
            _schedule_sweeper_locked()
    for old in stale:
        old.close()
    if override_homes:
        from browser import screen_lease as _bs_lease

        for home_key in override_homes:
            _bs_lease.get(home_key)


_epoch_hook_lock = threading.Lock()


def _ensure_epoch_cleanup_hook() -> None:
    if _epoch_hook_installed.is_set():
        return
    with _epoch_hook_lock:
        if _epoch_hook_installed.is_set():
            return
        from browser import screen_lease as _bs_lease

        def _on_epoch_end(home_key: str, ended_epoch: int) -> None:
            with _pool_lock:
                has_any = any(h == home_key and ep <= ended_epoch for (h, ep) in _epoch_overrides)
            if not has_any:
                return
            _override_cleanup_pool.submit(clear_epoch_overrides, home_key, ended_epoch)

        _bs_lease.on_epoch_end(_on_epoch_end)
        _epoch_hook_installed.set()


def _get_session(cdp_url: str, target_id: str) -> _TargetCDPSession:
    now = time.monotonic()
    stale: list[_TargetCDPSession] = []
    with _pool_lock:
        for key in [
            k
            for k, s in _sessions.items()
            if now - s.last_used > _POOL_IDLE_TTL_S and not _has_active_override_locked(k)
        ]:
            stale.append(_sessions.pop(key))
        key = (cdp_url, target_id)
        sess = _sessions.get(key)
        if sess is None:
            sess = _TargetCDPSession(cdp_url, target_id)
            _sessions[key] = sess
        _schedule_sweeper_locked()
    for old in stale:
        old.close()
    return sess


def close_target_sessions(cdp_url: Optional[str] = None, target_id: Optional[str] = None) -> None:
    """Drop pooled control sessions matching *cdp_url* / *target_id* (None = wildcard)."""
    removed: list[_TargetCDPSession] = []
    with _pool_lock:
        for key in list(_sessions):
            if (cdp_url is None or key[0] == cdp_url) and (target_id is None or key[1] == target_id):
                removed.append(_sessions.pop(key))
    for sess in removed:
        sess.close()


def clear_epoch_overrides(home_key: str, epoch: int) -> None:
    """Restore any viewport override applied during or before control lease *epoch* on *home_key*."""
    with _pool_lock:
        targets: set[tuple[str, str]] = set()
        for key in [k for k in _epoch_overrides if k[0] == home_key and k[1] <= epoch]:
            targets.update(_epoch_overrides.pop(key, set()))
    for cdp_url, target_id in targets:
        sess = _get_session(cdp_url, target_id)
        with sess.lock:
            # Recheck under both sess.lock and _pool_lock so a resize from a newer epoch that
            # completed while we waited cannot be clobbered by stale cleanup.
            with _pool_lock:
                claimed_by_newer = any(
                    (cdp_url, target_id) in tset
                    for (h, ep), tset in _epoch_overrides.items()
                    if h == home_key and ep > epoch
                )
            if claimed_by_newer:
                continue
            try:
                sess.call("Emulation.clearDeviceMetricsOverride", timeout=3.0)
            except Exception as exc:  # health: allow BLE001 -- tab or browser may already be closed
                logger.debug(
                    "clearDeviceMetricsOverride skipped for %s (%s): %s",
                    target_id,
                    redact_cdp_url(cdp_url),
                    redact_cdp_url(exc),
                )
                close_target_sessions(cdp_url, target_id)


def clear_viewer_overrides(home_key: str, viewer_id: str = "", *, epoch: Optional[int] = None) -> None:
    """Restore viewport overrides for *epoch* (or every tracked epoch on *home_key* if *epoch* is None)."""
    if epoch is not None:
        clear_epoch_overrides(home_key, epoch)
        return
    with _pool_lock:
        epochs = sorted(ep for (h, ep) in _epoch_overrides if h == home_key)
    for ep in epochs:
        clear_epoch_overrides(home_key, ep)


def _eval_focused_field(
    sess: _TargetCDPSession,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    res = sess.call(
        "Runtime.evaluate",
        {"expression": _FIELD_FOCUS_JS, "returnByValue": True, "awaitPromise": False},
        timeout=5.0,
        check_still_holder=check_still_holder,
    )
    value = ((res.get("result") or {}).get("value")) if isinstance(res, dict) else None
    return value if isinstance(value, str) and value in _VALID_FIELD_KINDS else None


def _dispatch_click(sess: _TargetCDPSession, event: dict[str, Any], state: dict[str, Any]) -> None:
    check = state.get("check_still_holder")
    x = _clamp_coord(event.get("x"))
    y = _clamp_coord(event.get("y"))
    btn_name, btn_mask = _MOUSE_BUTTONS.get(str(event.get("button") or "left").lower(), ("left", 1))
    clicks = max(1, min(3, int(event.get("click_count") or 1)))
    sess.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y, "buttons": 0}, check_still_holder=check, stop_on_page_change=True)
    sess.call(
        "Input.dispatchMouseEvent",
        {"type": "mousePressed", "x": x, "y": y, "button": btn_name, "buttons": btn_mask, "clickCount": clicks},
        check_still_holder=check,
        stop_on_page_change=True,
    )
    if sess.dialog_open:
        return
    sess.call(
        "Input.dispatchMouseEvent",
        {"type": "mouseReleased", "x": x, "y": y, "button": btn_name, "buttons": 0, "clickCount": clicks},
        check_still_holder=check,
    )


def _dispatch_mouse(sess: _TargetCDPSession, event: dict[str, Any], state: dict[str, Any]) -> None:
    check = state.get("check_still_holder")
    action = str(event.get("action") or "").lower()
    x = _clamp_coord(event.get("x"))
    y = _clamp_coord(event.get("y"))
    raw_btn = event.get("button")
    raw_btn_lower = str(raw_btn).lower() if raw_btn is not None else ""
    t_ms = event.get("t")
    if isinstance(t_ms, (int, float)) and not isinstance(t_ms, bool):
        prev_t = state.get("prev_pointer_t")
        if prev_t is not None and t_ms > prev_t and state["slept"] < _MAX_POINTER_BATCH_SLEEP_S:
            step = min(_MAX_POINTER_STEP_SLEEP_S, (float(t_ms) - float(prev_t)) / 1000.0)
            step = min(step, _MAX_POINTER_BATCH_SLEEP_S - state["slept"])
            if step > 0:
                time.sleep(step)
                state["slept"] += step
                if check is not None and not check():
                    raise ControlLostError("browser control lost during pointer gesture")
        state["prev_pointer_t"] = float(t_ms)
    if action == "down":
        btn_name, btn_mask = _MOUSE_BUTTONS.get(raw_btn_lower or "left", ("left", 1))
        sess.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y, "buttons": 0}, check_still_holder=check, stop_on_page_change=True)
        sess.call(
            "Input.dispatchMouseEvent",
            {"type": "mousePressed", "x": x, "y": y, "button": btn_name, "buttons": btn_mask, "clickCount": 1},
            check_still_holder=check,
            stop_on_page_change=True,
        )
        if not sess.dialog_open:
            sess.held_button = (btn_name, btn_mask)
    elif action == "move":
        if raw_btn_lower == "none":
            move_params: dict[str, Any] = {"type": "mouseMoved", "x": x, "y": y, "buttons": 0}
        elif raw_btn_lower in _MOUSE_BUTTONS:
            btn_name, btn_mask = _MOUSE_BUTTONS[raw_btn_lower]
            move_params = {"type": "mouseMoved", "x": x, "y": y, "button": btn_name, "buttons": btn_mask}
        elif sess.held_button is not None:
            btn_name, btn_mask = sess.held_button
            move_params = {"type": "mouseMoved", "x": x, "y": y, "button": btn_name, "buttons": btn_mask}
        else:
            move_params = {"type": "mouseMoved", "x": x, "y": y, "buttons": 0}
        sess.call(
            "Input.dispatchMouseEvent",
            move_params,
            check_still_holder=check,
            stop_on_page_change=True,
        )
    elif action == "up":
        if raw_btn_lower in _MOUSE_BUTTONS:
            btn_name, _ = _MOUSE_BUTTONS[raw_btn_lower]
        elif sess.held_button is not None:
            btn_name, _ = sess.held_button
        else:
            btn_name = "left"
        sess.held_button = None
        sess.call(
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": x, "y": y, "button": btn_name, "buttons": 0, "clickCount": 1},
            check_still_holder=check,
        )
    else:
        raise ValueError(f"unsupported mouse action: {action!r}")


def _dispatch_wheel(sess: _TargetCDPSession, event: dict[str, Any], state: dict[str, Any]) -> None:
    check = state.get("check_still_holder")
    x = _clamp_coord(event.get("x"))
    y = _clamp_coord(event.get("y"))
    dx = _clamp_delta(event.get("delta_x", 0))
    dy = _clamp_delta(event.get("delta_y", 0))
    if dx == 0 and dy == 0:
        return
    sess.call(
        "Input.dispatchMouseEvent",
        {"type": "mouseWheel", "x": x, "y": y, "deltaX": dx, "deltaY": dy},
        check_still_holder=check,
        stop_on_page_change=True,
    )


def _dispatch_key(sess: _TargetCDPSession, event: dict[str, Any], state: dict[str, Any]) -> None:
    check = state.get("check_still_holder")
    raw = str(event.get("key") or "")
    key, code, vk, text, modifiers = _parse_key_spec(raw)
    if not key:
        return
    base: dict[str, Any] = {"key": key, "modifiers": modifiers}
    if code:
        base["code"] = code
    if vk:
        base["windowsVirtualKeyCode"] = vk
        base["nativeVirtualKeyCode"] = vk
    down = {**base, "type": "keyDown" if text else "rawKeyDown"}
    if text:
        down["text"] = text
        down["unmodifiedText"] = text
    sess.call("Input.dispatchKeyEvent", down, check_still_holder=check, stop_on_page_change=True)
    if sess.dialog_open:
        return
    sess.call("Input.dispatchKeyEvent", {**base, "type": "keyUp"}, check_still_holder=check)


def _dispatch_text(sess: _TargetCDPSession, event: dict[str, Any], state: dict[str, Any]) -> None:
    check = state.get("check_still_holder")
    text = event.get("text")
    if isinstance(text, str) and text:
        sess.call("Input.insertText", {"text": text}, check_still_holder=check, stop_on_page_change=True)


_INPUT_HANDLERS: dict[str, Callable[[_TargetCDPSession, dict[str, Any], dict[str, Any]], None]] = {
    "click": _dispatch_click,
    "mouse": _dispatch_mouse,
    "wheel": _dispatch_wheel,
    "key": _dispatch_key,
    "text": _dispatch_text,
}


def dispatch_input(
    cdp_url: str,
    target_id: str,
    events: list[dict[str, Any]],
    *,
    check_focus: bool = False,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Send a bounded batch of human input events to *target_id* over CDP."""
    sess = _get_session(cdp_url, target_id)
    with sess.lock:
        sess.drain_events_locked()
        sess.reset_batch_flags()
        state: dict[str, Any] = {
            "prev_pointer_t": None,
            "slept": 0.0,
            "check_still_holder": check_still_holder,
        }
        sent = 0
        for event in events[:MAX_INPUT_EVENTS]:
            if check_still_holder is not None and not check_still_holder():
                raise ControlLostError("browser control changed during input batch")
            if sess.dialog_open or sess.navigated:
                break
            kind = str(event.get("kind") or "").lower()
            handler = _INPUT_HANDLERS.get(kind)
            if handler is None:
                raise ValueError(f"unsupported browser input kind: {kind!r}")
            try:
                handler(sess, event, state)
            except _PageChangedStop:
                break
            sent += 1
            if sess.dialog_open or sess.navigated:
                break

        if sess.navigated and not sess.dialog_open and sess.held_button is not None:
            btn_name, _ = sess.held_button
            sess.held_button = None
            with contextlib.suppress(Exception):  # health: allow BLE001 -- best-effort button release after navigation
                sess.call(
                    "Input.dispatchMouseEvent",
                    {"type": "mouseReleased", "x": 0.0, "y": 0.0, "button": btn_name, "buttons": 0, "clickCount": 1},
                    check_still_holder=check_still_holder,
                )

        result: dict[str, Any] = {
            "sent": sent,
            "navigated": bool(sess.navigated),
            "blocked_by_dialog": bool(sess.dialog_open),
            "focused_field": None,
            "focus_read": False,
        }
        if check_focus and sent == len(events[:MAX_INPUT_EVENTS]) and not sess.navigated and not sess.dialog_open:
            if check_still_holder is not None and not check_still_holder():
                raise ControlLostError("browser control changed before focus check")
            try:
                result["focused_field"] = _eval_focused_field(sess, check_still_holder=check_still_holder)
                result["focus_read"] = True
            except ControlLostError:
                raise
            except Exception as exc:  # health: allow BLE001 -- focus inspection is best-effort
                logger.debug("focused_field probe failed for %s: %s", target_id, redact_cdp_url(exc))
        return result


def _action_resize(
    sess: _TargetCDPSession,
    params: dict[str, Any],
    *,
    home_key: str,
    lease_epoch: int,
    resizable: bool,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    if not resizable:
        raise ValueError("this browser viewport cannot be resized")
    _ensure_epoch_cleanup_hook()
    width = max(100, min(8192, round(float(params.get("width") or 0))))
    height = max(100, min(8192, round(float(params.get("height") or 0))))
    target_key = (sess.cdp_url, sess.target_id)
    # Register BEFORE CDP call so a takeover or release while Emulation.setDeviceMetricsOverride
    # is in flight cannot miss cleanup.
    with _pool_lock:
        tset = _epoch_overrides.setdefault((home_key, lease_epoch), set())
        already_tracked = target_key in tset
        tset.add(target_key)
    try:
        sess.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 0, "mobile": False},
            check_still_holder=check_still_holder,
        )
    except ControlLostError:
        if not already_tracked:
            with _pool_lock:
                (_epoch_overrides.get((home_key, lease_epoch)) or set()).discard(target_key)
        raise
    if check_still_holder is not None and not check_still_holder():
        clear_epoch_overrides(home_key, lease_epoch)
        raise ControlLostError("browser control lost during resize")
    return {"ok": True, "width": width, "height": height}


def _action_clear_resize(
    sess: _TargetCDPSession,
    _params: dict[str, Any],
    *,
    home_key: str,
    lease_epoch: int,
    resizable: bool,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    if not resizable:
        raise ValueError("this browser viewport cannot be resized")
    sess.call("Emulation.clearDeviceMetricsOverride", check_still_holder=check_still_holder)
    with _pool_lock:
        (_epoch_overrides.get((home_key, lease_epoch)) or set()).discard((sess.cdp_url, sess.target_id))
    return {"ok": True}


def _action_reload(
    sess: _TargetCDPSession,
    _params: dict[str, Any],
    *,
    home_key: str,
    lease_epoch: int,
    resizable: bool,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    info = sess.call(
        "Target.getTargetInfo",
        {"targetId": sess.target_id},
        target_scoped=False,
        check_still_holder=check_still_holder,
    )
    url = str((info.get("targetInfo") or {}).get("url") or "")
    scheme = urlparse(url).scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("only http and https pages can be reloaded")
    sess.call("Page.reload", check_still_holder=check_still_holder)
    return {"ok": True}


def _action_focused_field(
    sess: _TargetCDPSession,
    _params: dict[str, Any],
    *,
    home_key: str,
    lease_epoch: int,
    resizable: bool,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    return {"ok": True, "field": _eval_focused_field(sess, check_still_holder=check_still_holder)}


def _action_dialog(
    sess: _TargetCDPSession,
    params: dict[str, Any],
    *,
    home_key: str,
    lease_epoch: int,
    resizable: bool,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    accept = True if params.get("accept") is None else bool(params.get("accept"))
    cdp_params: dict[str, Any] = {"accept": accept}
    prompt_text = params.get("prompt_text")
    if isinstance(prompt_text, str):
        cdp_params["promptText"] = prompt_text
    sess.call("Page.handleJavaScriptDialog", cdp_params, check_still_holder=check_still_holder)
    sess.dialog_open = False
    return {"ok": True}


_ACTION_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "resize": _action_resize,
    "clear_resize": _action_clear_resize,
    "reload": _action_reload,
    "focused_field": _action_focused_field,
    "dialog": _action_dialog,
}


def run_action(
    cdp_url: str,
    target_id: str,
    action: str,
    params: dict[str, Any],
    *,
    home_key: str,
    viewer_id: str = "",
    lease_epoch: int = 0,
    resizable: bool = True,
    check_still_holder: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Run one lease-gated tab action (``resize``, ``clear_resize``, ``reload``, ``focused_field``)."""
    del viewer_id  # overrides are scoped by (home_key, lease_epoch)
    handler = _ACTION_HANDLERS.get(action)
    if handler is None:
        raise ValueError(f"unsupported browser action: {action!r}")
    sess = _get_session(cdp_url, target_id)
    with sess.lock:
        if check_still_holder is not None and not check_still_holder():
            raise ControlLostError("browser control changed before action")
        return handler(
            sess,
            params,
            home_key=home_key,
            lease_epoch=lease_epoch,
            resizable=resizable,
            check_still_holder=check_still_holder,
        )
