"""Capture side of the cua-driver backend: window discovery, capture-target selection and capture()/list_windows()/
list_apps()/focus_app() (mixed into ``CuaDriverBackend``). Logger name stays ``tools.computer_use.cua_backend`` so
log-based tests and operators see one backend logger."""

from __future__ import annotations

import base64
import contextlib
import logging
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, Generator, List, Optional, Tuple

from tools.computer_use import app_blocklist
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement
from tools.computer_use.capture_hints import MAC_EMPTY_CAPTURE_HINT
from tools.computer_use.cua_backend_parse import (
    _apps_from_windows, _image_dimensions_from_bytes, _image_from_tool_result, _ingest_windows, _is_placeholder_id,
    _is_real_app_window, _parse_elements_from_structured, _parse_elements_from_tree, _parse_xprop_net_active_window,
    _positive_int, _split_tree_text, _windows_from_tool_result, _z_index_uninformative,
)
from tools.computer_use.atspi_page import UNSETTLED, Page
from tools.computer_use.native_ax import AXRead, parse_read

logger = logging.getLogger("tools.computer_use.cua_backend")

# Whole-screen intents: app="screen"/... -> composited `get_desktop_state` (pixels only); app="desktop" -> the OS
# shell window via list_windows, WITH interactable elements (icons, taskbar).
_FULL_SCREEN_SENTINELS = {"screen", "fullscreen", "full screen", "all"}
_DESKTOP_SHELL_SENTINELS = {"desktop"}
_APP_NAME_KEYS = ("bundle_id", "bundleId", "name", "app_name", "display_name")  # of a list_apps row
# Shell window identifiers (substring of app_name + title, case-insensitive). Windows: Progman/WorkerW =
# desktop, Shell_TrayWnd = taskbar; macOS: Finder/Dock. The backdrop subset is preferred over the taskbar.
_DESKTOP_WINDOW_NAMES = ("progman", "workerw", "program manager", "shell_traywnd", "taskbar", "finder", "desktop", "dock")
_DESKTOP_BACKDROP_NAMES = ("progman", "workerw", "program manager", "finder", "desktop")
_NO_DESKTOP_WINDOW_MSG = ("<no desktop/shell window found for app={app!r}; cua-driver captures one window at a time "
                          "and exposes no whole-virtual-desktop or per-monitor capture. Call list_apps / "
                          "capture(app='<AppName>') to target a specific window instead. On Windows the taskbar is "
                          "'Shell_TrayWnd' and the desktop is 'Progman'.>")
_NO_APP_MATCH_MSG = ("<no on-screen window matched app={app!r}; call list_apps to see available app names or bundle "
                     "IDs (macOS reports localized names, e.g. '計算機' instead of 'Calculator'; some Linux/Qt apps "
                     "only resolve via list_apps metadata)>")
_NO_DESKTOP_IMAGE_MSG = ("<get_desktop_state returned no image; the driver may predate the desktop capture lane — "
                         "try capture(app='<AppName>') for a specific window>")
_FULL_SCREEN_NOTE = ("full-screen capture has no interactable elements; to act on what you see, call "
                     "capture(app='<AppName>') for that app's clickable element list, or capture(app='desktop') for "
                     "the desktop shell (wallpaper icons / taskbar) with elements")

def _x11_probe_env(env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """The X11 settings of the screen cua-driver acts on (``cua_driver_child_env()``: a running Bot Desktop's
    DISPLAY/XAUTHORITY, not the gateway's), cut to what xprop/xdotool need. Xlib falls back to
    $HOME/.Xauthority when XAUTHORITY is unset."""
    if env is None:
        # health: allow PLC0415 -- cua_backend imports this mixin before defining cua_driver_child_env
        from tools.computer_use.cua_backend import cua_driver_child_env
        env = cua_driver_child_env()
    out = {key: env[key] for key in ("PATH", "DISPLAY", "XAUTHORITY", "HOME") if key in env}
    out["LC_ALL"] = "C"
    return out

def _linux_x11_active_window_id(env: Optional[dict[str, str]] = None) -> Optional[int]:
    """Best-effort read of ``_NET_ACTIVE_WINDOW`` via xprop on the driver's screen. Never raises."""
    if sys.platform != "linux":
        return None
    env = _x11_probe_env(env)
    if not env.get("DISPLAY"):
        return None
    try:
        proc = subprocess.run(["xprop", "-root", "_NET_ACTIVE_WINDOW"], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=2, check=False, stdin=subprocess.DEVNULL, env=env)
    except Exception:
        return None
    return _parse_xprop_net_active_window(proc.stdout or "") if proc.returncode == 0 else None

def _is_cua_driver_self_window(w: dict[str, Any]) -> bool:
    """True for the authorization daemon's own native window (normalized app name)."""
    app_name = str(w.get("app_name", "")).strip().lower()
    return re.sub(r"[\s_-]+", "", app_name) == "cuadriver"


def _select_capture_target(windows: list[dict[str, Any]], *, app_requested: bool,
                           exact_target: bool = False, active_window: Callable[[], Optional[int]] | None = None) -> dict[str, Any]:
    """Best window from z-sorted (frontmost-first) list_windows output. Unqualified default captures on
    Linux (no app filter, no exact target) skip desktop/shell helper windows first — targetable but capture
    as empty — and when every remaining candidate shares one ``z_index`` (the common X11 case)
    ``_NET_ACTIVE_WINDOW`` beats list order. Exact-target captures never pay for the ``xprop`` probe.

    Callers pass windows already sorted by ``z_index`` descending (higher = frontmost). When ordering is
    informative, keep that frontmost contract. See #58026.
    """
    pool = [w for w in windows if not w["off_screen"]]
    # Implicit captures skip the authorization daemon's own windows: the driver refuses to
    # operate on itself, so a frontmost self-window would fail the capture instead of falling
    # through to the next real window (#94527). Keep the old target when only self-windows
    # exist, so the driver still reports its normal refusal. Exact targets stay untouched.
    if not exact_target:
        external = [w for w in pool if not _is_cua_driver_self_window(w)]
        if external:
            pool = external
    if not exact_target and not app_requested and sys.platform == "linux":
        pool = [w for w in pool if _is_real_app_window(w)] or pool
        if pool and _z_index_uninformative(pool):
            active_id = (active_window or _linux_x11_active_window_id)()
            if active_id is not None and (hit := [w for w in pool if w.get("window_id") == active_id]):
                return hit[0]
    return pool[0] if pool else windows[0]

def _sorted_windows(out: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalised list_windows rows, ``z_index`` DESCENDING (frontmost first = default capture/focus target)."""
    return sorted(_ingest_windows(_windows_from_tool_result(out)), key=lambda w: w["z_index"], reverse=True)

def _tree_and_title(out: dict[str, Any]) -> tuple[str, str]:
    """``(tree_markdown, window_title)`` from a get_window_state result."""
    tree = _split_tree_text(data if isinstance((data := out.get("data")), str) else "")[1]
    title = (out.get("structuredContent") or {}).get("window_title")
    if not isinstance(title, str) or not title:
        title = match.group(1) if (match := re.search(r'AXWindow\s+"([^"]+)"', tree)) else ""
    return tree, title

_BTF_UNSUPPORTED_MSG = "The connected cua-driver does not advertise the standalone bring_to_front tool."


def _window_elements(out: dict[str, Any]) -> list[UIElement]:
    """Capture and input verification must interpret legacy and structured rows identically."""
    rows = (out.get("structuredContent") or {}).get("elements")
    if isinstance(rows, list) and rows:
        return _parse_elements_from_structured(rows)
    return _parse_elements_from_tree(_tree_and_title(out)[0])


def _gws_is_empty(out: dict[str, Any]) -> bool:
    """True when a get_window_state result carries neither a screenshot nor a parseable tree. Modern
    drivers put the payload in structuredContent with no markdown tree — that is NOT empty."""
    sc_ = out.get("structuredContent") or {}
    return not (out.get("images") or sc_.get("elements") or sc_.get("screenshot_png_b64")
                or _parse_elements_from_tree(_tree_and_title(out)[0]))

def _png_metrics(png_b64: str, width: int, height: int) -> tuple[int, int, int]:
    """``(png_bytes_len, width, height)``; the sniffed size wins when the bytes carry a readable PNG/JPEG header."""
    try:
        raw = base64.b64decode(png_b64, validate=False)
    except Exception:
        return len(png_b64) * 3 // 4, width, height
    detected_width, detected_height = _image_dimensions_from_bytes(raw)
    return len(raw), *((detected_width, detected_height) if detected_width and detected_height else (width, height))

def _is_desktop_window(w: dict[str, Any], names: tuple[str, ...] = _DESKTOP_WINDOW_NAMES) -> bool:
    return any(name in f"{w.get('app_name', '')} {w.get('title', '')}".lower() for name in names)


def _wait_receipt(out: dict[str, Any]) -> Optional[bool]:
    """Only an explicit unsupported/refused result can switch to the legacy check."""
    result = out.get("structuredContent")
    receipt = result.get("steps") if isinstance(result, dict) else None
    if receipt is None and isinstance(result, dict) and result.get("code") in ("not_allowed", "unsupported"):
        return None
    if out.get("isError") is True and not receipt:
        raise RuntimeError(out.get("data") or "cua-driver run_steps failed")
    return (isinstance(result, dict) and out.get("isError") is not True and isinstance(receipt, list) and len(receipt) == 1
            and isinstance(receipt[0], dict) and receipt[0].get("tool") == "wait_for"
            and result.get("ok") is True and receipt[0].get("ok") is True)


class _CaptureMixin:
    """capture()/list_windows()/list_apps()/focus_app() and their window-discovery helpers."""

    # What the last capture() read before its frame; empty for an exact target, which it never looks up.
    capture_listing: list[dict[str, Any]] = []
    # The page its frame shows. Read before and after the frame, to notice a page that loads meanwhile.
    capture_page: Optional[Page] = None
    _walk_truncated = False  # the last window read said the driver stopped its walk early

    def page_shown(self, target: dict[str, int]) -> Optional[Page]:
        return None  # Only a backend with a local accessibility bus can tell pages apart.

    def still_shows(self, target: dict[str, int], page: Page) -> bool:
        return False

    _pressed_before: Optional[str] = None  # ``last_pressed`` as ``page_shown`` last began to look

    def last_pressed(self, target: dict[str, int]) -> Optional[str]:
        return None  # Only a backend with a verified local X display can ask.

    def _capture_active_window(self) -> Optional[int]:
        return None  # Only a backend with a verified local display can break a tie.

    def _local_mac(self) -> bool:
        if sys.platform != "darwin":
            return False
        from tools.computer_use import cua_backend as _cb  # health: allow PLC0415 -- cua_backend imports this mixin before defining sandbox_mcp_invocation
        return type(self._session) is _cb._CuaDriverSession and _cb.sandbox_mcp_invocation() is None

    # (pid, window_id) -> the app name the driver gave that window.
    _window_apps: dict[tuple[int, int], str] = {}  # replaced, never mutated in place

    if TYPE_CHECKING:
        _session: Any
        _session_id: str
        _active_pid: Optional[int]
        _active_window_id: Optional[int]

        def _clear_active_target(self) -> None: ...
        def _set_active_target(self, target: dict[str, Any]) -> None: ...
        def bring_to_front(self, *, pid: int, window_id: Optional[int] = None) -> ActionResult: ...

    @contextmanager
    def _disarming(self) -> Generator[None, None, None]:
        """Forget the sticky target when the wrapped capture-stage step raises."""
        try:
            yield
        except Exception:
            self._clear_active_target()
            raise

    def _failed_capture(self, mode: str, message: str = "") -> CaptureResult:
        """Return an empty capture after disarming any prior target context."""
        self._clear_active_target()
        return CaptureResult(mode=mode, width=0, height=0, window_title=message)

    def _call_capture_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Call a capture-stage tool and disarm state on transport or logical failure."""
        with self._disarming():
            out = self._session.call_tool(name, args)
            if out.get("isError") is True:
                message = out.get("data")
                raise RuntimeError(f"cua-driver {name} failed"
                                   + (f": {message}" if isinstance(message, str) and message else ""))
        return out

    def _cli_refetch(self, name: str, args: dict[str, Any], timeout: float, what: str,
                     warning: str, *warning_args: Any) -> Optional[dict[str, Any]]:
        """MCP came back empty/imageless without raising: log *warning*, then a one-shot call over the CLI
        transport (different daemon socket). None on failure."""
        logger.warning(warning, *warning_args)
        try:
            cli_out = self._session._call_tool_via_cli(name, args, timeout)
        except Exception as cli_exc:
            logger.error("cua-driver CLI re-fetch for %s failed: %s", what, cli_exc)
            return None
        if cli_out.get("isError") is not True:
            return cli_out
        if name == "list_windows":
            logger.error("cua-driver CLI re-fetch for list_windows returned an error")
        self._clear_active_target()
        return None

    def _fetch_or_refetch(self, name: str, args: dict[str, Any], timeout: float, what: str,
                          empty: Callable[[dict[str, Any]], bool], warning: str, *warning_args: Any) -> dict[str, Any]:
        """``_call_capture_tool`` whose result, when *empty*, is replaced by a non-empty CLI re-fetch (the
        MCP result stands when the CLI fails too)."""
        out = self._call_capture_tool(name, args)
        cli_out = self._cli_refetch(name, args, timeout, what, warning, *warning_args) if empty(out) else None
        return cli_out if cli_out is not None and not empty(cli_out) else out

    def list_all_windows(self) -> list[dict[str, Any]]:
        """Also the minimized and hidden windows, which can still take background input. A failure reads as empty and
        keeps the input target: callers only look for a title to compare."""
        try:
            out = self._session.call_tool("list_windows", {"on_screen_only": False, "session": self._session_id})
        except Exception as exc:
            logger.warning("listing hidden windows failed: %s", type(exc).__name__, exc_info=True)
            return []
        return [] if out.get("isError") is True else _sorted_windows(out)

    def list_windows(self) -> list[dict[str, Any]]:
        """Visible windows frontmost-first, re-fetching over the CLI transport when MCP returns nothing."""
        windows = _sorted_windows(self._fetch_or_refetch(
            "list_windows", {"on_screen_only": True, "session": self._session_id}, 20.0, "list_windows",
            lambda out: not _sorted_windows(out),
            "cua-driver list_windows returned no windows over MCP; re-fetching via CLI transport"))
        rows = [((w["pid"], w["window_id"]), w["app_name"]) for w in windows]
        # A nameless row keeps the name list_apps gave it.
        self._window_apps = {pair: known for pair, name in rows if (known := name or self._window_apps.get(pair, ""))}
        return windows

    def _refuse_blocked_app(self, target: dict[str, Any], *, exact: bool = False) -> None:
        """Raise ``AppBlocked``, disarmed, when *target*'s real app is blocklisted. Every path that selects a window
        calls this before reading, raising or arming it. An *exact* pid/window_id carries only the caller's label, so
        its app is looked up; one the driver can't name (or discovery being down) stays usable."""
        pair = (target["pid"], target["window_id"])
        name, title = "" if exact else target["app_name"], target.get("title") or ""
        if exact and pair not in self._window_apps:
            with contextlib.suppress(Exception):
                title = next((w["title"] for w in self.list_windows() if (w["pid"], w["window_id"]) == pair), "")
        names = [known] if (known := name or self._window_apps.get(pair, "")) else []
        if not names:  # X11 can list a window without its app
            with contextlib.suppress(Exception):
                names = [str(app[key]) for app in self.list_apps() if _positive_int(app.get("pid")) == pair[0]
                         for key in _APP_NAME_KEYS if app.get(key)]
        for candidate in names or [title]:
            if (refusal := app_blocklist.denial(candidate, "app of the selected window")) is not None:
                self._clear_active_target()
                raise app_blocklist.AppBlocked(refusal)
        if names:  # an app still unknown is looked up again next time: discovery may only have been down
            self._window_apps = {**self._window_apps, pair: names[0]}

    def _match_windows_for_app(self, windows: list[dict[str, Any]], app: str) -> list[dict[str, Any]]:
        """Resolve ``app=``: exact window names, then exact list_apps aliases (Linux ``list_windows`` can
        omit the app name that ``list_apps`` keeps), then substrings — querying ``Code`` must not silently
        select ``Visual Studio Code`` because it is frontmost."""
        app_lower = app.strip().lower()
        _name = lambda w: str(w.get("app_name", "")).lower()
        direct_exact = [w for w in windows if app_lower and app_lower == _name(w).strip()]
        if not app_lower or direct_exact:
            return direct_exact
        try:
            running_apps = self.list_apps()
        except Exception as exc:
            # A title can still be the only usable identity on X11 when app enumeration is unavailable,
            # so keep the title fallback below.
            logger.debug("computer_use list_apps fallback failed for %r: %s", app, exc)
            running_apps = []
        exact_pids, partial_pids = set(), set()
        for raw_app in running_apps:
            pid = _positive_int(raw_app.get("pid")) if isinstance(raw_app, dict) else None
            if pid is not None and raw_app.get("running") is not False:
                aliases = {value.strip().lower() for key in _APP_NAME_KEYS
                           if isinstance((value := raw_app.get(key)), str) and value.strip()}
                if app_lower in aliases:
                    exact_pids.add(pid)
                elif any(app_lower in alias for alias in aliases):
                    partial_pids.add(pid)
        if exact_pids:
            # The named app is running: with no window of its own, a substring or title hit is another app's window.
            return [w for w in windows if w.get("pid") in exact_pids]
        # Some X11 backends expose a title but no app name. Restrict the final fallback to nameless rows so
        # a localized app name is not overridden merely because its title happens to be in the caller's language.
        tiers = ([w for w in windows if app_lower in _name(w)],
                 [w for w in windows if w.get("pid") in partial_pids],
                 [w for w in windows if not _name(w).strip() and app_lower in str(w.get("title", "")).lower()])
        return next((matched for matched in tiers if matched), [])

    def _resolve_capture_windows(self, mode: str, app: Optional[str], pid: Optional[int],
                                 window_id: Optional[int]) -> list[dict[str, Any]] | CaptureResult:
        """Candidate windows for capture(), or a failed CaptureResult."""
        if pid is not None or window_id is not None:
            # An exact pid/window pair is both the stable capture_after target and the escape hatch when
            # discovery is unavailable on X11.
            if pid is None or window_id is None:
                return self._failed_capture(mode, "<capture targeting requires both pid and window_id>")
            if (target_pid := _positive_int(pid)) is None or (target_window_id := _positive_int(window_id)) is None:
                return self._failed_capture(mode, "<capture targeting requires positive integer pid and window_id>")
            return [{"app_name": app or "", "pid": target_pid, "window_id": target_window_id, "off_screen": False,
                     "title": "", "z_index": 0}]
        with self._disarming():
            windows = self.capture_listing = self.list_windows()
        if not windows:
            # Diagnose instead of a bare 0x0: the dominant real-world cause on Linux is a locked desktop session.
            from tools.computer_use import cua_backend as _cb
            return self._failed_capture(mode, _cb._empty_discovery_reason())
        if not app:
            return windows
        if app.strip().lower() in _DESKTOP_SHELL_SENTINELS:
            # Desktop-shell request: the OS shell window WITH its interactable elements (desktop icons), so
            # "click the taskbar" works. Prefer the backdrop (Progman/WorkerW/Finder) over the taskbar so the
            # capture shows the full desktop rather than the task strip.
            desktop = sorted((w for w in windows if _is_desktop_window(w)),
                             key=lambda w: not _is_desktop_window(w, _DESKTOP_BACKDROP_NAMES))
            return desktop or self._failed_capture(mode, _NO_DESKTOP_WINDOW_MSG.format(app=app))
        # When the filter matches nothing, say so instead of silently capturing the frontmost window — on
        # macOS list_windows returns the localized app name (e.g. "計算機"), so `app="Calculator"` legitimately misses.
        return self._match_windows_for_app(windows, app) or self._failed_capture(mode, _NO_APP_MATCH_MSG.format(app=app))

    def _gws_args(self) -> dict[str, Any]:
        """``get_window_state`` args.

        ``max_elements`` bounds the DRIVER's accessibility walk, not just its response: tool.py caps the
        surfaced element window at ``_DEFAULT_MAX_ELEMENTS`` (100) and spills the rest to a cache file, so
        walking a 1,444-node Electron tree — or Finder's, whose AX surface is pathologically slow — buys
        latency and nothing else. The bounded tree is a prefix of the unbounded one, so the elements the
        model sees are unchanged. ``computer_use.ax_max_elements`` tunes it; 0 omits the override
        (Cua >= 0.35 defaults to 250 nodes, not an unlimited walk).
        """
        args: dict[str, Any] = {"pid": self._active_pid, "window_id": self._active_window_id,
                                "session": self._session_id}
        from tools.computer_use import cua_backend as _cb  # lazy: cua_backend imports this module at import time
        if capped := _cb._cua_configured_ax_max_elements():
            args["max_elements"] = capped
        # Cua >= 0.35 defaults to compact Markdown without tokens or frames.
        if self._session.supports_input_value("get_window_state", "tree_format", "elements"):
            args["tree_format"] = "elements"
            # Windows UI Automation can time out before the first node, even on a small window.
            if sys.platform == "win32" and self._session.supports_input_value("get_window_state", "timeout_ms", 4000):
                args["timeout_ms"] = 4000
        return args

    def _wait_args(self, pid: int, window_id: int, label: str) -> dict[str, Any]:
        return {
            "session": self._session_id, "pid": pid, "window_id": window_id,
            "expect": [{"element": {"selector": {"label_contains": label}, "exists": True}}],
            "timeout_ms": 1500, "stable_samples": 1, "include_screenshot": False,
        }

    def _ax_args(self, pid: int, window_id: int, include_screenshot: bool) -> dict[str, Any]:
        args = {**self._gws_args(), "pid": pid, "window_id": window_id, "include_screenshot": include_screenshot}
        # Native query walks beyond the standard node prefix. A busy Chromium
        # tree can exhaust the driver's one-second default before reaching the page.
        if self._session.supports_input_value("get_window_state", "timeout_ms", 4000):
            args["timeout_ms"] = 4000
        return args

    def can_wait_for_label(self, *, pid: int, window_id: int, label: str) -> bool:
        accepts = self._session.supports_input_value
        read = self._ax_args(pid, window_id, include_screenshot=True)
        return (read.get("tree_format") == "elements"
                and all(accepts("verify_state", k, v) for k, v in self._wait_args(pid, window_id, label).items())
                and all(accepts("get_window_state", k, v) for k, v in read.items()))

    def _native_wait(self, pid: int, window_id: int, label: str) -> Optional[bool]:
        """None means no event wait was available. Never retry an uncertain outcome."""
        args = {"session": self._session_id, "pid": pid, "window_id": window_id,
                "steps": [{"wait_for": {"name": label, "timeout_ms": 1500}}]}
        if not self._session.supports_event_wait(args):
            return None
        with self._disarming():
            out = self._session.call_tool("run_steps", args)
            return _wait_receipt(out)

    def wait_for_label(self, *, pid: int, window_id: int, label: str) -> None:
        """A wake is not a target. Only an unsupported check may fall back, within one budget."""
        args = self._wait_args(pid, window_id, label)
        started = time.monotonic()
        satisfied = self._native_wait(pid, window_id, label)
        if satisfied is None:
            args["timeout_ms"] -= int((time.monotonic() - started) * 1000)
            if args["timeout_ms"] > 0:
                out = self._call_capture_tool("verify_state", args)
                result = out.get("structuredContent")
                satisfied = isinstance(result, dict) and result.get("status") == "satisfied" and result.get("stable") is True
        if not satisfied:
            self._clear_active_target()
            raise ValueError("Control not confirmed before refresh; inspect the current window")

    def capture_for_press(self, *, pid: int, window_id: int, app: str, label: str) -> CaptureResult:
        """Resolve a bound press on a new projection, never a cached or differential read."""
        # Filtering is optional; a complete, token-validated structured read is not.
        # A generic capture can silently omit a second match beyond the driver's cap.
        can_filter = (not self._local_mac() and len(label) <= 512
                      and self._session.supports_input_property("get_window_state", "query"))
        result = self.read_ax(pid=pid, window_id=window_id, query=label if can_filter else None)
        if result.capture is None:
            raise ValueError("No fresh AX projection")
        return result.capture

    def read_ax(self, *, pid: int, window_id: int, query: str | None = None,
                since: str | None = None, include_screenshot: bool = False, max_depth: int | None = None) -> AXRead:
        """Exact-window AX read. Only fresh, complete, token-bearing projections can arm input.

        Native diffs invalidate even unchanged tokens and omit unchanged rows. Request a new
        projection before input; never merge a diff into the action map or the notebook.
        ``max_depth`` leaves out everything deeper, which the driver still reports as a complete walk.
        """
        self._clear_active_target()
        if any(type(i) is not int or i <= 0 for i in (pid, window_id)):
            raise ValueError("AX read requires an exact pid and window_id")
        target = {"pid": pid, "window_id": window_id}
        args = self._ax_args(pid, window_id, include_screenshot)
        if args.get("tree_format") != "elements":
            raise ValueError("Structured AX reads are unavailable")
        for key, value in (("query", query), ("since", since)):
            if value is not None:
                if not isinstance(value, str) or not value.strip() or len(value) > 512:
                    raise ValueError(f"Invalid AX {key}")
                args[key] = value
        if max_depth is not None:  # rows are cheap at this depth, so the node bound must not cut the list short
            args.update(max_depth=max_depth, max_elements=max(2000, args.get("max_elements", 0)))
        if not all(self._session.supports_input_property("get_window_state", k)
                   for k in ("include_screenshot", "query", "since", "max_depth") if k in args):
            raise ValueError("Unsupported native AX read")
        self._refuse_blocked_app(target, exact=True)
        self.capture_listing, page = [], self.page_shown(target)
        out = self._call_capture_tool("get_window_state", args)
        self.capture_page = page if self._same_page(target, page) else UNSETTLED
        result = parse_read(out.get("structuredContent") or {}, args)
        if result.capture and result.capture.elements:
            self._set_active_target(target)
            self._last_app = result.capture.app
            self._snapshot_tokens = {e.index: e.element_token for e in result.capture.elements if e.element_token}
            self._snapshot_elements = {e.index: e for e in result.capture.elements}
            self._snapshot_read = args, (out.get("structuredContent") or {}).get("window_bounds")
        return result

    def _same_page(self, target: dict[str, int], page: Optional[Page]) -> bool:
        if not page:
            return self.page_shown(target) is None
        # A person can leave the page and be back by now. The keys or clicks that did it are still on record.
        return self.still_shows(target, page) and self.last_pressed(target) == self._pressed_before

    def _capture_vision(self) -> tuple[Optional[str], Optional[str], list[UIElement], str]:
        """Pixels only, ``elements`` always empty: ``(png_b64, mime, [], window_title)``. Drivers advertising the
        cheaper standalone ``screenshot`` tool use it; current drivers folded PNG capture into ``get_window_state``
        (tree DISCARDED here). Before discovery ran we still try ``screenshot`` first and fall back, so the path
        self-heals on any driver version."""
        png_b64, image_mime_type, window_title = None, None, ""
        args = self._gws_args()
        args.pop("tree_format", None)
        args.pop("timeout_ms", None)
        if self._session._has_tool("screenshot") or not self._session.capabilities_discovered:
            png_b64, image_mime_type = _image_from_tool_result(self._call_capture_tool("screenshot", {
                "window_id": self._active_window_id, "format": "jpeg", "quality": 85, "session": self._session_id}))
        if not png_b64:
            # "Unknown tool: screenshot" or an empty image part -> get_window_state. The title is cheap
            # and useful; `elements` stays empty by contract. Keep the compact default on both transports.
            gws_out = self._call_capture_tool("get_window_state", args)
            (png_b64, image_mime_type), (_, window_title) = _image_from_tool_result(gws_out), _tree_and_title(gws_out)
        if not png_b64:
            cli_out = self._cli_refetch(
                "get_window_state", args, 30.0, "vision screenshot",
                "cua-driver vision capture returned no image over MCP (window_id=%s); re-fetching via CLI transport",
                self._active_window_id) or {}
            if cli_out.get("images"):
                png_b64, image_mime_type = cli_out["images"][0], "image/png"
        return png_b64, image_mime_type, [], window_title

    def _capture_window_state(self) -> tuple[Optional[str], Optional[str], list[UIElement], str]:
        """AX tree + screenshot. Returns ``(png_b64, mime, elements, window_title)``."""
        # A flaky bridge can return a degenerate result (no screenshot AND no parseable tree) WITHOUT raising
        # — a silent 0x0 to the model. Distinct from the EAGAIN path handled in call_tool: here MCP "succeeded".
        gws_args = self._gws_args()
        gws_out = self._fetch_or_refetch(
            "get_window_state", gws_args, 30.0, "get_window_state", _gws_is_empty,
            "cua-driver get_window_state returned an empty result over MCP (pid=%s window_id=%s); re-fetching via CLI "
            "transport", self._active_pid, self._active_window_id)
        _, window_title = _tree_and_title(gws_out)
        # Prefer the canonical structuredContent.elements (real frames); the markdown regex fallback yields
        # (0,0,0,0) bounds.
        # Surface 2 of NousResearch/hermes-agent#47072: prefer the canonical structuredContent.elements
        # array (trycua/cua#1961). Falls back to markdown regex parsing for cua-driver builds that didn't
        # carry the structured shape — those bounds come back (0,0,0,0); the structured path preserves real
        # frames.
        elements = _window_elements(gws_out)
        # Elements-only responses omit the Markdown that previously supplied the title.
        window_title = window_title or next((e.label for e in elements if e.role == "AXWindow"), "")
        # Tokens are tied to this snapshot: overwrite the whole map (and clear it when the new capture carries none).
        self._snapshot_tokens = {e.index: e.element_token for e in elements if e.element_token}
        self._snapshot_elements = {e.index: e for e in elements}
        sc = gws_out.get("structuredContent") or {}
        self._snapshot_read, self._walk_truncated = (gws_args, sc.get("window_bounds")), sc.get("truncated") is True
        return *_image_from_tool_result(gws_out), elements, window_title

    def capture(self, mode: str = "som", app: Optional[str] = None, pid: Optional[int] = None,
                window_id: Optional[int] = None) -> CaptureResult:
        """Capture the frontmost on-screen window or an exact known target: `list_windows` +
        `get_window_state` (ax/som) or `screenshot` (vision). Only the structured
        ``structuredContent.windows`` shape is supported."""
        self.capture_listing, self.capture_page = [], None
        # Schema-filler ids (models zero-fill optional properties) must not read as a targeting request.
        pid, window_id = [None if _is_placeholder_id(v) else v for v in (pid, window_id)]
        exact_target = pid is not None or window_id is not None
        # Full-screen lane bypasses enumeration entirely (also keeps screenshots working when Windows UIA
        # enumeration hangs). app='desktop' deliberately does NOT take it: desktop icons stay clickable.
        if not exact_target and app and app.strip().lower() in _FULL_SCREEN_SENTINELS:
            return self._capture_full_screen(mode)
        windows = self._resolve_capture_windows(mode, app, pid, window_id)
        if isinstance(windows, CaptureResult):
            return windows
        target = _select_capture_target(windows, app_requested=bool(app), exact_target=exact_target,
                                        active_window=self._capture_active_window)
        self._refuse_blocked_app(target, exact=exact_target)
        self._set_active_target(target)
        app_name = target["app_name"]
        # Record the resolved app so capture_after= follow-ups re-target the same app rather than falling back
        # to the frontmost window.
        if app or not self._last_app:
            self._last_app = app_name or app or ""
        take = self._capture_vision if mode == "vision" else self._capture_window_state
        page, frame = self.page_shown(target), take()
        if not self._same_page(target, page):  # it loaded meanwhile, or the first read of its tree made it known
            page, frame = self.page_shown(target), take()
            page = page if self._same_page(target, page) else UNSETTLED
        self.capture_page = page
        png_b64, image_mime_type, elements, window_title = frame
        png_bytes_len, width, height = _png_metrics(png_b64, 0, 0) if png_b64 else (0, 0, 0)
        return CaptureResult(mode=mode, width=width, height=height, png_b64=png_b64, elements=elements, app=app_name,
                             window_title=window_title, png_bytes_len=png_bytes_len, image_mime_type=image_mime_type,
                             ax_max_elements=0 if mode == "vision" else self._gws_args().get("max_elements", 0),
                             ax_truncated=mode != "vision" and self._walk_truncated,
                             note=MAC_EMPTY_CAPTURE_HINT if not (png_b64 or elements) and self._local_mac() else "")

    def _capture_full_screen(self, mode: str) -> CaptureResult:
        """Composited PrtScn-style grab via `get_desktop_state` (the shell window would only show wallpaper + icons).
        Never enumerates, so it also works when Windows UIA hangs. Pixels only — `elements` is empty and `note` points
        the model at the interactive lanes. ``capture_scope`` is switched to desktop for the call and restored afterwards.

        Bonus resilience (2ndNatureAI, #60081): this lane works even when Windows UIA enumeration
        (`list_windows` / `list_apps`) hangs (trycua/cua#2110/#2113), because it never enumerates.
        """
        self._clear_active_target()
        previous_scope: Optional[str] = None
        try:
            sc = self._session.call_tool("get_config", {"session": self._session_id}, timeout=10.0).get("structuredContent")
            previous_scope = sc["capture_scope"] if isinstance(sc, dict) and isinstance(sc.get("capture_scope"), str) else None
        except Exception as e:
            logger.debug("cua-driver get_config before full-screen capture failed: %s", e)
        _set_scope = lambda value: self._session.call_tool(
            "set_config", {"key": "capture_scope", "value": value, "session": self._session_id}, timeout=10.0)
        try:
            if previous_scope != "desktop":
                _set_scope("desktop")
            out = self._call_capture_tool("get_desktop_state", {"session": self._session_id})
        finally:
            if previous_scope and previous_scope != "desktop":
                try:
                    _set_scope(previous_scope)
                except Exception as e:
                    logger.debug("cua-driver restore capture_scope failed: %s", e)
        png_b64, image_mime_type = _image_from_tool_result(out)
        if not png_b64:
            return self._failed_capture(mode, _NO_DESKTOP_IMAGE_MSG)
        sc = out.get("structuredContent") or {}
        png_bytes_len, width, height = _png_metrics(png_b64, int(sc.get("screenshot_width") or sc.get("screen_width") or 0),
                                                    int(sc.get("screenshot_height") or sc.get("screen_height") or 0))
        return CaptureResult(mode="vision", width=width, height=height, png_b64=png_b64, app="screen",
                             window_title="Full screen (composited)", png_bytes_len=png_bytes_len,
                             image_mime_type=image_mime_type, note=_FULL_SCREEN_NOTE)

    def list_apps(self) -> list[dict[str, Any]]:
        out = self._session.call_tool("list_apps", {"session": self._session_id})
        structured, data = out.get("structuredContent"), out.get("data")
        # structuredContent is canonical; empty lists fall through so a populated compatibility envelope
        # (older drivers, CLI fallback) can still recover, then apps derived from the windows payload.
        candidates = (lambda: structured.get("apps") if isinstance(structured, dict) else None,
                      lambda: data, lambda: data.get("apps") if isinstance(data, dict) else None,
                      lambda: out.get("apps"), lambda: _apps_from_windows(_windows_from_tool_result(out)))
        for candidate in candidates:
            if isinstance((apps := candidate()), list) and apps:
                return apps
        # Old text-only drivers retain a small, name/PID-only fallback.
        return [{"name": m.group(1).strip(), "pid": int(m.group(2))}
                for m in map(re.compile(r'(.+?)\s+\(pid\s+(\d+)\)').search, data.splitlines()) if m] if isinstance(data, str) else []

    def focus_app(self, app: str, raise_window: bool = False) -> ActionResult:
        """Pure window-selector (store pid/window_id so later input hits the right process) — background
        automation never needs to raise a window. ``raise_window=True`` is explicit, separately approved,
        and uses the standalone ``bring_to_front`` tool."""
        with self._disarming():
            matched = self._match_windows_for_app(self.list_windows(), app)
        # No silent fallback to the frontmost window: that hides the real failure (often a localized macOS
        # app-name mismatch).
        if not matched:
            self._clear_active_target()
            return ActionResult(ok=False, action="focus_app", message=f"No on-screen window found for app '{app}'.")
        self._refuse_blocked_app(target := matched[0])
        self._set_active_target(target)
        self._last_app = target["app_name"] or app  # retained for back-compat diagnostics
        if not raise_window:
            return ActionResult(ok=True, action="focus_app", message=f"Targeted {target['app_name']} (pid "
                                f"{self._active_pid}, window {self._active_window_id}) without raising window.")
        if not self._session._has_tool("bring_to_front"):
            return ActionResult(ok=False, action="focus_app", code="bring_to_front_unsupported", message=_BTF_UNSUPPORTED_MSG)
        pid = self._active_pid
        if pid is None:
            return ActionResult(ok=False, action="focus_app", message=f"No active pid for app '{app}'.")
        focused = self.bring_to_front(pid=pid, window_id=self._active_window_id)
        if focused.ok:
            focused.action = "focus_app"
            focused.meta["target_selected"] = True
        return focused
