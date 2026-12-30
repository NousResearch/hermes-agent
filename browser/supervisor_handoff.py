"""CDP supervisor mixin for live human browser takeover (screencast frames + input + navigation).

Follows the same mixin pattern as ``browser.supervisor_dialogs.DialogSupervisionMixin`` and
``browser.supervisor_frames.FrameTrackingMixin`` so human takeover drives the exact active
Chromium tab the agent was just using — no duplicate browser, no conflicting CDP port.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional, TYPE_CHECKING

logger = logging.getLogger(__name__)

_ALLOWED_MOUSE_EVENTS = frozenset({"mousePressed", "mouseReleased", "mouseMoved", "mouseWheel"})
_ALLOWED_MOUSE_BUTTONS = frozenset({"none", "left", "middle", "right"})
_ALLOWED_KEY_EVENTS = frozenset({"keyDown", "keyUp", "rawKeyDown", "char"})
_ALLOWED_NAV_ACTIONS = frozenset({"back", "forward", "reload"})


def _schedule_supervisor(supervisor: Any, coro: Any, *, timeout: float = 10.0) -> Any:
    """Run ``coro`` on the supervisor's background asyncio loop."""
    from browser.supervisor import _schedule
    return _schedule(coro, supervisor._loop, timeout=timeout)


class HandoffSupervisionMixin:
    """Adds live screenshot, page-state, pointer, keyboard, and navigation commands to CDPSupervisor."""

    if TYPE_CHECKING:
        _loop: Any

        def current_page_session(self) -> Optional[str]: ...

        async def _cdp(
            self,
            method: str,
            params: Optional[dict[str, Any]] = None,
            *,
            session_id: Optional[str] = None,
            timeout: Optional[float] = 10.0,
        ) -> dict[str, Any]: ...

    def get_page_state(self, *, timeout: float = 5.0) -> dict[str, Any]:
        """Return ``{url, title, width, height, dpr}`` for the currently supervised page."""
        sid = self.current_page_session()
        if not sid:
            return {"ok": False, "error": "no_active_page"}

        async def _state() -> dict[str, Any]:
            res = await self._cdp(
                "Runtime.evaluate",
                {
                    "expression": (
                        "(() => ({ url: location.href, title: document.title || '', "
                        "width: Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1280), "
                        "height: Math.max(1, window.innerHeight || document.documentElement.clientHeight || 720), "
                        "dpr: window.devicePixelRatio || 1 }))()"
                    ),
                    "returnByValue": True,
                },
                session_id=sid,
                timeout=timeout,
            )
            val = (res.get("result") or {}).get("result", {}).get("value")
            if not isinstance(val, dict):
                return {"ok": False, "error": "page_state_unavailable"}
            return {
                "ok": True,
                "url": str(val.get("url") or ""),
                "title": str(val.get("title") or ""),
                "width": int(val.get("width") or 1280),
                "height": int(val.get("height") or 720),
                "dpr": float(val.get("dpr") or 1.0),
            }

        try:
            return _schedule_supervisor(self, _state(), timeout=timeout)
        except Exception:  # health: allow BLE001 -- CDP transport/timeout boundary returns typed failure dict
            logger.debug("handoff get_page_state failed", exc_info=True)
            return {"ok": False, "error": "page_state_failed"}

    def capture_handoff_frame(self, *, quality: int = 82, timeout: float = 6.0) -> dict[str, Any]:
        """Capture one JPEG frame + current viewport metadata from the active tab."""
        sid = self.current_page_session()
        if not sid:
            return {"ok": False, "error": "no_active_page"}
        clamped_quality = max(20, min(95, int(quality)))

        async def _grab() -> dict[str, Any]:
            shot = await self._cdp(
                "Page.captureScreenshot",
                {"format": "jpeg", "quality": clamped_quality, "fromSurface": True},
                session_id=sid,
                timeout=timeout,
            )
            data_b64 = (shot.get("result") or {}).get("data") or ""
            if not data_b64:
                return {"ok": False, "error": "empty_frame"}
            meta = await self._cdp(
                "Runtime.evaluate",
                {
                    "expression": (
                        "(() => ({ url: location.href, title: document.title || '', "
                        "width: Math.max(1, window.innerWidth || 1280), "
                        "height: Math.max(1, window.innerHeight || 720) }))()"
                    ),
                    "returnByValue": True,
                },
                session_id=sid,
                timeout=min(timeout, 3.0),
            )
            val = (meta.get("result") or {}).get("result", {}).get("value") or {}
            return {
                "ok": True,
                "jpeg_b64": data_b64,
                "url": str(val.get("url") or ""),
                "title": str(val.get("title") or ""),
                "width": int(val.get("width") or 1280),
                "height": int(val.get("height") or 720),
            }

        try:
            return _schedule_supervisor(self, _grab(), timeout=timeout)
        except Exception:  # health: allow BLE001 -- CDP transport/timeout boundary returns typed failure dict
            logger.debug("handoff capture_handoff_frame failed", exc_info=True)
            return {"ok": False, "error": "capture_failed"}

    def dispatch_handoff_mouse(
        self,
        event_type: str,
        x: float,
        y: float,
        *,
        button: str = "left",
        click_count: int = 1,
        delta_x: float = 0.0,
        delta_y: float = 0.0,
        modifiers: int = 0,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Forward a human pointer / touch / wheel event directly to CDP."""
        if event_type not in _ALLOWED_MOUSE_EVENTS:
            return {"ok": False, "error": "invalid_mouse_event"}
        if not all(math.isfinite(float(v)) for v in (x, y, delta_x, delta_y)):
            return {"ok": False, "error": "invalid_mouse_coords"}
        btn = button if button in _ALLOWED_MOUSE_BUTTONS else "left"
        sid = self.current_page_session()
        if not sid:
            return {"ok": False, "error": "no_active_page"}

        params: dict[str, Any] = {
            "type": event_type,
            "x": float(x),
            "y": float(y),
            "modifiers": int(modifiers),
        }
        if event_type in ("mousePressed", "mouseReleased"):
            params["button"] = btn
            params["clickCount"] = max(1, min(3, int(click_count)))
        elif event_type == "mouseWheel":
            params["deltaX"] = float(delta_x)
            params["deltaY"] = float(delta_y)

        async def _send() -> dict[str, Any]:
            await self._cdp("Input.dispatchMouseEvent", params, session_id=sid, timeout=timeout)
            return {"ok": True}

        try:
            return _schedule_supervisor(self, _send(), timeout=timeout)
        except Exception:  # health: allow BLE001 -- CDP transport/timeout boundary returns typed failure dict
            logger.debug("handoff dispatch_handoff_mouse failed", exc_info=True)
            return {"ok": False, "error": "mouse_dispatch_failed"}

    def dispatch_handoff_key(
        self,
        event_type: str,
        *,
        key: str = "",
        code: str = "",
        text: str = "",
        windows_virtual_key_code: int = 0,
        modifiers: int = 0,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Forward a human key event directly to CDP (never logged so passwords stay private)."""
        if event_type not in _ALLOWED_KEY_EVENTS:
            return {"ok": False, "error": "invalid_key_event"}
        sid = self.current_page_session()
        if not sid:
            return {"ok": False, "error": "no_active_page"}

        params: dict[str, Any] = {"type": event_type, "modifiers": int(modifiers)}
        if key:
            params["key"] = str(key)[:32]
        if code:
            params["code"] = str(code)[:32]
        if text:
            params["text"] = str(text)[:64]
            params["unmodifiedText"] = str(text)[:64]
        if windows_virtual_key_code:
            params["windowsVirtualKeyCode"] = int(windows_virtual_key_code)
            params["nativeVirtualKeyCode"] = int(windows_virtual_key_code)

        async def _send() -> dict[str, Any]:
            await self._cdp("Input.dispatchKeyEvent", params, session_id=sid, timeout=timeout)
            return {"ok": True}

        try:
            return _schedule_supervisor(self, _send(), timeout=timeout)
        except Exception:  # health: allow BLE001 -- secret-bearing keystroke boundary must never log payload
            logger.debug("handoff dispatch_handoff_key failed")
            return {"ok": False, "error": "key_dispatch_failed"}

    def dispatch_handoff_text(self, text: str, *, timeout: float = 5.0) -> dict[str, Any]:
        """Insert text directly via CDP ``Input.insertText`` (works for iOS/Android virtual keyboards)."""
        if not isinstance(text, str) or not text:
            return {"ok": False, "error": "empty_text"}
        sid = self.current_page_session()
        if not sid:
            return {"ok": False, "error": "no_active_page"}

        async def _send() -> dict[str, Any]:
            await self._cdp("Input.insertText", {"text": text}, session_id=sid, timeout=timeout)
            return {"ok": True}

        try:
            return _schedule_supervisor(self, _send(), timeout=timeout)
        except Exception:  # health: allow BLE001 -- secret-bearing text boundary must never log payload
            logger.debug("handoff dispatch_handoff_text failed")
            return {"ok": False, "error": "text_dispatch_failed"}

    def dispatch_handoff_nav(self, action: str, *, timeout: float = 8.0) -> dict[str, Any]:
        """Run a simple browser chrome action (back / forward / reload) on the active tab."""
        if action not in _ALLOWED_NAV_ACTIONS:
            return {"ok": False, "error": "invalid_nav_action"}
        sid = self.current_page_session()
        if not sid:
            return {"ok": False, "error": "no_active_page"}

        async def _nav() -> dict[str, Any]:
            if action == "reload":
                await self._cdp("Page.reload", {}, session_id=sid, timeout=timeout)
                return {"ok": True}
            hist = await self._cdp("Page.getNavigationHistory", {}, session_id=sid, timeout=timeout)
            res = hist.get("result") or {}
            idx = int(res.get("currentIndex", -1))
            entries = res.get("entries") or []
            target_idx = idx - 1 if action == "back" else idx + 1
            if 0 <= target_idx < len(entries):
                entry_id = entries[target_idx].get("id")
                if entry_id is not None:
                    await self._cdp(
                        "Page.navigateToHistoryEntry",
                        {"entryId": int(entry_id)},
                        session_id=sid,
                        timeout=timeout,
                    )
                    return {"ok": True}
            return {"ok": False, "error": "history_boundary"}

        try:
            return _schedule_supervisor(self, _nav(), timeout=timeout)
        except Exception:  # health: allow BLE001 -- CDP transport/timeout boundary returns typed failure dict
            logger.debug("handoff dispatch_handoff_nav(%s) failed", action, exc_info=True)
            return {"ok": False, "error": "nav_failed"}
