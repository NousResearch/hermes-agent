"""Held paths on a driver that dropped the separate press, move and release (cua-driver 0.87.0, Linux X11).

Its one ``drag`` takes over the real pointer and only follows a straight line. A second, private process of the older
driver Hermes pins for this does the hold instead. It starts at the first held path, is kept for the next ones and
stops with the session; every other call stays on the main driver."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from tools.computer_use import cua_backend_driver as _driver
from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_backend_daemon import _EmbeddedCuaDaemon
from tools.computer_use.cua_backend_session import _AsyncBridge, _CuaDriverSession, pixel_frame
from tools.context import is_interrupted

_POLICY_ENV = ("CUA_DRIVER_POLICY_FILE", "CUA_DRIVER_MANAGED_POLICY_FILE")
_NEEDS_HELPER = "0.87.0"
_STALE_AFTER_S = 10.0  # a first-use download can outlast what the capture showed

_MISMATCH = "The window no longer matches the screenshot the path was measured in. Capture again."


def _refuse(message: str, code: str) -> ActionResult:
    return ActionResult(ok=False, action="drag_path", message=f"{message} No input was sent.", code=code)


class _HeldPathMixin:
    """Routes ``drag_path`` through the older driver. Mixed into ``CuaDriverBackend``."""

    _held_helper: Any = None
    _image_cap: Optional[int] = None  # the screenshot size limit this session set on the main driver

    if TYPE_CHECKING:
        _session: Any
        _session_id: str
        _last_target: Optional[dict[str, Any]]
        _embedded_daemon: Optional[_EmbeddedCuaDaemon]

        def _local_x11(self) -> Optional[dict[str, str]]: ...

    def _held_paths_need_helper(self) -> bool:
        # A driver chosen by the user is never supplemented with another one.
        return (self._session.driver_version == _NEEDS_HELPER
                and not os.environ.get(_driver._CUA_DRIVER_CMD_ENV, "").strip() and self._local_x11() is not None)

    def _driver_limits(self) -> bool:
        """True when rules written for the main driver apply. The helper's tools have other names: a manifest cannot
        list them (0.87.0 rejects it) and a policy that denies ``drag`` would not stop them."""
        env = _driver._cb().cua_driver_child_env()
        return bool(self._embedded_daemon and self._embedded_daemon.manifest_applies) or any(map(env.get, _POLICY_ENV))

    def _drop_held_helper(self) -> None:
        helper, self._held_helper = self._held_helper, None
        if helper is not None:
            helper.stop()

    def _start_held_helper(self) -> Any:
        # health: allow PLC0415 -- cua_backend imports this mixin before defining the backend class
        from tools.computer_use.cua_backend import CuaDriverBackend

        class HeldPathDriver(CuaDriverBackend):
            """The older driver in a private process of its own, under the same permission mode and screen."""

            def __init__(self, owner: Any, command: str) -> None:
                self.permission_mode, self._session_id = owner.permission_mode, owner._session_id
                main = owner._embedded_daemon
                self._embedded_daemon = main and _EmbeddedCuaDaemon(command, main.permission_mode)
                self._bridge = _AsyncBridge()
                self._session = _CuaDriverSession(self._bridge, self._embedded_daemon, driver_cmd=command)
                self._session.notebook_start = owner._session.notebook_start
                if self._embedded_daemon is not None:
                    self._embedded_daemon.notebook_start = main.notebook_start
                self._clear_active_target()

        helper = HeldPathDriver(self, _driver.legacy_gesture_driver())
        try:
            helper._open_transport()  # no saved settings are written: they belong to the main driver
        except BaseException:
            helper.stop()
            raise
        return helper

    def _drag_path_by_helper(self, path: list[list[int]], target: dict[str, Any],
                             fence: Callable[[], None]) -> ActionResult:
        """One hold through the helper, or nothing: never the main driver's drag, which would move the real pointer."""
        if self._driver_limits():
            return _refuse("A capability manifest or driver policy limits this session, and it cannot cover the separate "
                           "driver that held paths need. Use a plain drag between two points.", "drag_path_unsupported")
        frame = self._session.pixel_frames.get(target["window_id"])
        if frame is None or frame[0] != target["pid"]:
            return _refuse("The path has no screenshot of this window to be measured in. Capture it with a screenshot.",
                           "screenshot_context_missing")
        if self._held_helper is None:
            began = time.monotonic()
            try:
                self._held_helper = self._start_held_helper()
            except Exception as exc:  # health: allow BLE001 -- nothing was sent; refuse with the cause
                return _refuse(f"The driver that holds the button along a path is unavailable: {exc}", "drag_path_unsupported")
            if time.monotonic() - began > _STALE_AFTER_S:
                return _refuse("Held paths are ready now, but preparing them took a while. Capture again, then draw.",
                               "stale_capture")
        helper = self._held_helper

        def checked() -> None:
            fence()
            if is_interrupted():
                raise RuntimeError("Interrupted")

        done = False
        try:
            read = {**target, "session": self._session_id, "include_accessibility_tree": False,  # element tokens stay valid
                    **({"max_image_dimension": self._image_cap} if self._image_cap else {})}
            # The main driver first, after any download: is this still the window and size the model saw?
            seen = self._session.call_tool("get_window_state", read)
            if seen.get("isError") or pixel_frame(seen) != frame or self._last_target != target:
                return _refuse(f"{_MISMATCH} {seen.get('data') or ''}".strip() if seen.get("isError") else _MISMATCH,
                               "stale_capture")
            # The helper measures x/y in its own screenshot, which must be the same size as the one the model saw.
            seen = helper._session.call_tool("get_window_state", read)
            if seen.get("isError"):
                return _refuse(f"The driver that holds the button along a path refused this window: {seen.get('data')}",
                               "drag_path_unsupported")
            if pixel_frame(seen) != frame:
                return _refuse(_MISMATCH, "stale_capture")
            helper._set_active_target(target)
            result = helper.drag_path(path, checked)
            done = result.ok and result.effect != "suspected_noop"
            if not done and not result.code:  # the helper went away without an answer; never replay
                result.code = "transport_outcome_unknown"
                result.message += " Part of the path may have been drawn. Capture again before deciding what to do."
            return result
        finally:
            if not done:  # a failed or cut-off hold must not leak into the next one
                self._drop_held_helper()
