"""Opt-in macOS window screen, backed by the already-installed Cua Driver.

One profile owns the native screen at a time. This is a cooperative tool boundary;
Finder/Safari remain applications in the logged-in user's account, not a VM.
"""
from __future__ import annotations

import contextvars
import json
import time
from pathlib import Path

import psutil

from hermes_constants import get_hermes_home, secure_parent_dir
from hermes_platform.host.facts import os_family
from bots.desktop import placement

TRANSPORT = "native-window-v1"
_viewing = contextvars.ContextVar("native_screen_viewing", default=False)


def enabled() -> bool:
    if os_family() != "darwin" or placement.resolve().where != placement.GATEWAY:
        return False
    from hermes_cli.config import load_config_readonly
    return (load_config_readonly().get("bot_desktop") or {}).get("native_macos") is True


def desktop_mode() -> bool:
    from hermes_cli.config import load_config_readonly
    return enabled() and (load_config_readonly().get("bot_desktop") or {}).get("native_mode") == "desktop"


def allowed_apps() -> set[str]:
    from hermes_cli.config import load_config_readonly
    cfg = load_config_readonly().get("bot_desktop") or {}
    return {str(x).casefold() for x in cfg.get("native_apps", ["Finder", "Safari"])} | set(_read(_state("native-file-apps.json")))


def _state(name: str) -> Path:
    return get_hermes_home() / "bot-desktop" / name


def _owner_path() -> Path:
    from gateway.status import _get_lock_dir
    return _get_lock_dir() / "native-macos-screen.json"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise RuntimeError("Invalid native screen state; stop and start the screen again")
    return data


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    secure_parent_dir(path)
    # Readers use the same lock as writers where state is mutable across processes.
    import os
    with open(path, "w", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        json.dump(data, f)


def running() -> bool:
    if not enabled() or not _state("native-running").exists():
        return False
    from bots.desktop.runtime import _flocked
    path = _owner_path()
    with _flocked(path.with_suffix(".lock")):
        return _read(path).get("home") == str(get_hermes_home())


def start() -> None:
    if not enabled():
        raise RuntimeError("Enable bot_desktop.native_macos for a local macOS profile first")
    from bots.desktop.runtime import _flocked
    from tools.computer_use.cua_backend_driver import cua_driver_binary_available
    if not cua_driver_binary_available():
        raise RuntimeError("Install Cua Driver with hermes computer-use install")
    path = _owner_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _flocked(path.with_suffix(".lock")):
        owner = _read(path).get("home")
        if owner and owner != str(get_hermes_home()) and (Path(owner) / "bot-desktop/native-running").exists():
            raise RuntimeError("Another profile owns the native Mac screen; stop its screen before switching")
        _write(path, {"home": str(get_hermes_home())})
        _write(_state("native-running"), {})


def stop() -> bool:
    from bots.desktop.runtime import _flocked
    path = _owner_path()
    with _flocked(path.with_suffix(".lock")):
        was_running = _state("native-running").exists()
        _state("native-running").unlink(missing_ok=True)
        _state("native-file-apps.json").unlink(missing_ok=True)
        if _read(path).get("home") == str(get_hermes_home()):
            path.unlink(missing_ok=True)
    return was_running


def target() -> dict:
    from bots.desktop.runtime import _flocked
    with _flocked(_state("native-target.lock")):
        return _read(_state("native-target.json"))


def select(window: dict) -> None:
    from bots.desktop.runtime import _flocked
    if window.get("app_name", "").casefold() not in allowed_apps():
        raise ValueError("This app is not enabled for the native screen")
    identity = {k: window[k] for k in ("pid", "window_id", "app_name")}
    identity["created"] = psutil.Process(identity["pid"]).create_time()
    with _flocked(_state("native-target.lock")):
        _write(_state("native-target.json"), identity)


def record_file_target(window: dict) -> None:
    """Make the receiving app visible only to the profile that explicitly opened its document."""
    if not enabled() or not running():
        return
    from bots.desktop.runtime import _flocked
    path = _state("native-file-apps.json")
    with _flocked(path.with_suffix(".lock")):
        apps = _read(path)
        apps[window["app_name"].casefold()] = True
        _write(path, apps)
    select(window)


def record_agent_target(window: dict) -> None:
    """Follow native computer_use's exact window without letting viewer capture re-target the bot."""
    if _viewing.get() or not enabled() or not running():
        return
    if window.get("app_name", "").casefold() in allowed_apps():
        select(window)


def status(profile: str):
    from bots.desktop.runtime import DesktopStatus
    from tools.computer_use.cua_backend_driver import cua_driver_binary_available
    installed = cua_driver_binary_available()
    return DesktopStatus(profile=profile, supported=True, installed=True, missing=[], running=running(),
                         pid=None, display="macOS · main desktop" if desktop_mode() else "macOS · shared apps",
                         socket=None, geometry="1600x900" if desktop_mode() else "window", browser=None,
                         install_command=None, transport="rfb" if desktop_mode() else TRANSPORT,
                         blocker=None if installed else "Run hermes computer-use install, then grant CuaDriver Accessibility and Screen Recording")


class NativeViewer:
    """One exact-target Cua session per authenticated viewer, with serialized calls."""

    def __init__(self, viewer_id: str):
        self.viewer_id = viewer_id
        self.backend = None
        self.frame_id = ""
        self.frame_target: dict = {}
        self.bounds = None
        self.image_size = None
        self.elements = []
        self.epoch = -1
        self._preview_digest = None
        self._window_cache = []
        self._window_cache_at = 0.0

    def _backend(self):
        if self.backend is None:
            from tools.computer_use.cua_backend import CuaDriverBackend, _cua_configured_permission_mode
            backend = CuaDriverBackend(permission_mode=_cua_configured_permission_mode())
            backend.start()
            self.backend = backend
        return self.backend

    def close(self):
        if self.backend is not None:
            self.backend.stop()

    def _windows(self, *, refresh=False) -> list[dict]:
        if refresh or time.monotonic() - self._window_cache_at >= .75:
            apps = allowed_apps()
            self._window_cache = [w for w in self._backend().list_windows()
                                  if not w.get("off_screen") and w.get("app_name", "").casefold() in apps]
            self._window_cache_at = time.monotonic()
        return self._window_cache

    def _visible_to_me(self, held) -> bool:
        from bots.desktop import lease
        return held.holder == lease.AGENT or held.viewer_id == self.viewer_id

    def _validate_target(self, selected: dict, windows: list[dict]) -> dict:
        match = next((w for w in windows if w["pid"] == selected.get("pid")
                      and w["window_id"] == selected.get("window_id")), None)
        if match is None or psutil.Process(match["pid"]).create_time() != selected.get("created"):
            self.frame_id = ""
            raise ValueError("The selected window closed, moved off screen or relaunched. Select an available window.")
        return match

    def frame(self) -> dict:
        if desktop_mode():
            from bots.desktop.native_desktop import frame
            return frame(self)
        import secrets
        from bots.desktop import lease
        before = lease.get()
        if not self._visible_to_me(before):
            self.frame_id = ""
            return {"type": "paused", "message": "Another viewer is in control"}
        windows = self._windows()
        selected = target()
        if not selected and windows:
            select(windows[0])
            selected = target()
        if not selected:
            return {"type": "empty", "windows": windows, "message": "Open Finder or Safari on this Mac"}
        try:
            self._validate_target(selected, windows)
        except (ValueError, psutil.Error) as exc:
            return {"type": "empty", "windows": windows, "message": str(exc)}
        token = _viewing.set(True)
        try:
            from bots.desktop.native_preview import capture_preview
            cap = capture_preview(self._backend(), selected)
        finally:
            _viewing.reset(token)
        if not running() or lease.get().epoch != before.epoch or target() != selected:
            self.frame_id = ""
            return {"type": "paused", "message": "Control or target changed; refreshing"}
        if not cap.png_b64:
            raise RuntimeError(cap.window_title or "Cua Driver returned no image; check Screen Recording permission")
        self.bounds = next((e.bounds for e in cap.elements if e.role == "AXWindow" and e.bounds[2] > 0), None)
        self.image_size = (cap.width, cap.height)
        self.elements = []  # preview nodes are never input grounding
        self.frame_target, self.epoch, self.frame_id = selected, before.epoch, secrets.token_urlsafe(12)
        from bots.desktop.native_preview import display_image
        self._preview_digest, image = display_image(cap, self._preview_digest, (selected, before.epoch))
        return {"type": "frame", "frame_id": self.frame_id, "epoch": self.epoch, "target": selected,
                "windows": windows, "width": cap.width, "height": cap.height,
                **image}

    def dispatch(self, message: dict) -> dict:
        from bots.desktop import lease
        from bots.desktop.native_input import perform_input
        if not running():
            raise RuntimeError("Native Mac screen is stopped")
        if desktop_mode():
            from bots.desktop.native_desktop import dispatch
            return dispatch(self, message)
        if message.get("type") == "frame":
            return self.frame()
        held = lease.get()
        if held.holder != lease.HUMAN or held.viewer_id != self.viewer_id:
            raise ValueError("Take over before selecting a window or sending input")
        if message.get("type") == "select":
            window = next((w for w in self._windows() if w["pid"] == message.get("pid")
                           and w["window_id"] == message.get("window_id")), None)
            if window is None:
                raise ValueError("Window is unavailable or not enabled")
            select(window)
            self.frame_id = ""
            return self.frame()
        if not self.frame_id or message.get("frame_id") != self.frame_id or held.epoch != self.epoch:
            raise ValueError("Stale screen frame; refresh before sending input")
        if target() != self.frame_target:
            raise ValueError("Screen target changed; refresh before sending input")
        self._validate_target(self.frame_target, self._windows(refresh=True))
        # Recheck after discovery: the viewer can hand back while native calls are pending.
        if lease.get().epoch != held.epoch:
            raise ValueError("Control changed before input")
        # Preview frames do not supply action tokens. Ground input on a fresh exact-window capture.
        old_geometry = (self.bounds, self.image_size)
        token = _viewing.set(True)
        try:
            cap = self._backend().capture(mode="som", app=self.frame_target["app_name"],
                                          pid=self.frame_target["pid"], window_id=self.frame_target["window_id"])
        finally:
            _viewing.reset(token)
        bounds = next((e.bounds for e in cap.elements if e.role == "AXWindow"), None)
        if not cap.png_b64 or not running() or lease.get().epoch != held.epoch or target() != self.frame_target:
            self.frame_id = ""
            raise ValueError("Control or target changed before input")
        if message.get("type") == "click" and ((cap.width, cap.height) != old_geometry[1]
                                                or (old_geometry[0] is not None and bounds != old_geometry[0])):
            self.frame_id = ""
            raise ValueError("Window geometry changed; refresh before pointing")
        self.bounds, self.image_size, self.elements = bounds, (cap.width, cap.height), cap.elements
        self.frame_id = ""  # consume before dispatch, including a failed or unknown-outcome action
        result = perform_input(self._backend(), message, self.image_size, self.bounds, self.elements)
        if not result.ok:
            raise RuntimeError(result.message or result.code or "Native input was refused")
        return self.frame()
