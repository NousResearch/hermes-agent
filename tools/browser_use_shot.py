"""Screenshot and tab helpers that browser_exec installs over browser-harness's own.

Chrome draws no compositor frame for a hidden tab, and some remotes (Browser Use cloud) never answer
``Page.captureScreenshot`` with ``format: "png"`` for one, so the harness's ``capture_screenshot()`` hangs
for its full 60 s IPC timeout. Its ``new_tab()`` and its daemon both create tabs with ``background=True``,
so the tab the agent drives is often hidden. browser_harness is a pinned third-party dependency; this
module is loaded by file path inside the harness process (``harness_command()``), so it imports nothing
from Hermes at import time and touches the harness only through the helpers module it is given.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import uuid
from typing import Any, Callable, Optional

# A png that has not arrived by then will not: a visible tab answers in well under a second, a hidden
# one on Browser Use cloud never does. jpeg on the same hidden tab answers in a few seconds.
PNG_DEADLINE_S = 10.0
JPEG_DEADLINE_S = 60.0
_HARNESS_MODULE = "browser_harness.helpers"
SHOT_PREFIX = "browser_exec_"
SHOT_NAME = re.compile(r"browser_exec_[0-9a-f]{32}\.png")
_log = logging.getLogger("hermes_browser_use_shot")


def _default_shot_path() -> str:
    try:
        from browser_harness import _ipc  # the harness's own per-user temp dir
        return str(_ipc._TMP / "shot.png")
    except (ImportError, AttributeError):
        return os.path.join(tempfile.gettempdir(), "shot.png")


def _png_bytes(data: bytes, fmt: str, max_dim: Optional[int]) -> bytes:
    """The capture as png, shrunk to *max_dim* per side when larger."""
    if fmt == "png" and not max_dim:
        return data
    from PIL import Image  # health: allow PLC0415 -- as in _write_shot: Pillow loads only for a jpeg or a resize
    with Image.open(io.BytesIO(data)) as img:
        if fmt == "png" and not (max_dim and max(img.size) > max_dim):
            return data
        if max_dim and max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim))
        out = io.BytesIO()
        img.save(out, format="PNG")
    return out.getvalue()


def _publish(png: bytes, shot_dir: str, shot_log: str) -> str:
    """Save *png* as a new uniquely named file in *shot_dir*, where it appears only once complete, and
    list its name in *shot_log*, which browser_exec reads back to know which files this call made. The
    file is staged beside *shot_log*, in a folder no sandbox mounts or syncs."""
    name = f"{SHOT_PREFIX}{uuid.uuid4().hex}.png"
    staged = os.path.join(os.path.dirname(shot_log), name)
    final = os.path.join(shot_dir, name)
    try:
        with open(staged, "wb") as f:
            f.write(png)
        os.replace(staged, final)
    finally:
        with contextlib.suppress(OSError):
            os.remove(staged)
    try:
        with open(shot_log, "a", encoding="utf-8") as log:
            log.write(name + "\n")
    except OSError as e:  # the capture exists; it only goes unlisted
        _log.warning("capture_screenshot: could not list %s: %s", final, e)
    return final


def _bring_to_front_if_hidden(cdp: Callable[..., Any], current_tab: Callable[[], dict]) -> None:
    """Activate the attached tab when the page reports it is hidden. A visible tab is left alone, so a
    capture never takes window focus it does not need."""
    try:
        state = cdp("Runtime.evaluate", expression="document.visibilityState", returnByValue=True)
        if (state.get("result") or {}).get("value") != "hidden":
            return
        cdp("Target.activateTarget", targetId=current_tab()["targetId"])
    # A CDP error (Lightpanda has no Target.activateTarget) or a slow IPC round trip: capture anyway.
    except (RuntimeError, OSError, KeyError):
        return


def _write_shot(data: bytes, path: str, fmt: str) -> None:
    """Write ``data`` (encoded as ``fmt``) to ``path``, re-encoding a jpeg as png when the path says png:
    callers and the screenshot embed trust the extension."""
    if fmt == "jpeg" and path.lower().endswith(".png"):
        from PIL import Image
        Image.open(io.BytesIO(data)).save(path, format="PNG")
        return
    with open(path, "wb") as f:
        f.write(data)


def make_capture_screenshot(cdp: Callable[..., Any], current_tab: Callable[[], dict],
                            activate_hidden: Callable[[], bool] = lambda: False,
                            shot_dir: Optional[str] = None, shot_log: Optional[str] = None,
                            may_publish: Callable[[], bool] = lambda: True) -> Callable[..., str]:
    """``activate_hidden()`` is true only on a cloud or Bot Desktop browser: on the user's own or
    connected Chrome, activating the agent's tab would switch the tab they are looking at. Every backend
    keeps the bounded png attempt and the jpeg fallback. A capture with no path gets its own file in
    *shot_dir* when there is one, listed in *shot_log*: the harness's temp dir is out of reach of gateway delivery,
    ``vision_analyze`` on a remote backend and the sandbox's cache mount, and every capture there is
    the same ``shot.png``. ``may_publish()``, asked once the capture is taken, is false once a person has taken
    the screen during the call: what they type must not reach the sandbox, so that capture stays in the temp dir."""
    def capture_screenshot(path=None, full=False, max_dim=None):
        """Save a PNG of the current viewport and return its path. Set max_dim=1800 on a 2x display to keep
        the file under the 2000px-per-side limit some image-aware LLMs enforce."""
        if activate_hidden():
            _bring_to_front_if_hidden(cdp, current_tab)
        fmt = "png"
        try:
            r = cdp("Page.captureScreenshot", _response_timeout=PNG_DEADLINE_S,
                    format="png", captureBeyondViewport=full)
        except TimeoutError:
            fmt = "jpeg"
            try:
                r = cdp("Page.captureScreenshot", _response_timeout=JPEG_DEADLINE_S,
                        format="jpeg", quality=90, captureBeyondViewport=full)
            except TimeoutError as e:
                raise RuntimeError(
                    f"Page.captureScreenshot timed out (png after {PNG_DEADLINE_S:g}s, "
                    f"jpeg after {JPEG_DEADLINE_S:g}s)") from e
        data = base64.b64decode(r["data"])
        if not path and shot_dir and shot_log:
            png = _png_bytes(data, fmt, max_dim)
            if may_publish():
                try:
                    return _publish(png, shot_dir, shot_log)
                except OSError as e:  # an unwritable or vanished cache must not lose the capture
                    _log.warning("capture_screenshot: image cache unavailable, using the harness temp dir: %s", e)
            path = _default_shot_path()
            with open(path, "wb") as f:
                f.write(png)
            return path
        path = os.fspath(path or _default_shot_path())  # a pathlib.Path works too
        _write_shot(data, path, fmt)
        if max_dim:
            from PIL import Image
            with Image.open(path) as img:
                if max(img.size) > max_dim:
                    img.thumbnail((max_dim, max_dim))
                    img.save(path)
        return path
    return capture_screenshot


def make_new_tab(new_tab: Callable[..., Any], cdp: Callable[..., Any],
                 activate: Callable[[], bool] = lambda: True) -> Callable[..., Any]:
    def new_tab_in_front(url="about:blank"):
        """Open (or reuse a blank) tab, navigate to url, and bring it to the front on a cloud or Bot Desktop browser."""
        tid = new_tab(url)
        if tid and activate():
            try:
                cdp("Target.activateTarget", targetId=tid)
            # The tab exists either way; a provider that rejects activation leaves it in the background.
            except (RuntimeError, OSError) as e:
                _log.warning("new_tab: Target.activateTarget failed, tab left in background: %s", e)
        return tid
    return new_tab_in_front


def make_goto_url(goto_url: Callable[..., Any], new_tab: Callable[..., Any], cdp: Callable[..., Any],
                  current_tab: Callable[[], dict]) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """``(goto_url, new_tab)`` where ``goto_url`` also brings its tab to the front. The harness's
    ``new_tab(url)`` navigates through ``goto_url``: that call leaves the activation to ``make_new_tab``."""
    in_new_tab = False

    def goto_url_in_front(url):
        """Navigate the current tab to url and bring it to the front."""
        r = goto_url(url)
        if not in_new_tab:
            # Browser-level calls only: the page's own JS thread may be busy or behind a dialog mid-load.
            try:
                cdp("Target.activateTarget", targetId=current_tab()["targetId"])
            except (RuntimeError, OSError, KeyError) as e:
                _log.warning("goto_url: Target.activateTarget failed, tab left in background: %s", e)
        return r

    def new_tab_once(url="about:blank"):
        nonlocal in_new_tab
        in_new_tab = True
        try:
            return new_tab(url)
        finally:
            in_new_tab = False

    return goto_url_in_front, new_tab_once


def _is_harness_helper(fn: Any) -> bool:
    """True for the harness's own helper; a same-named function from the agent's workspace
    ``agent_helpers.py`` (loaded into the helpers module at import) is the agent's choice."""
    return callable(fn) and getattr(fn, "__module__", "") == _HARNESS_MODULE


# Which browser the tabs may be activated on, decided by browser_exec from the route it resolved.
ACTIVATE_NEVER = "never"        # local, connected or real-profile Chrome: a human may be looking at it
ACTIVATE_ALWAYS = "always"      # a cloud provider's session whose CDP endpoint Hermes itself resolved
ACTIVATE_IF_CLOUD = "if-cloud"  # BU_AUTOSPAWN: the harness picks the browser (a listening local Chrome wins)
# The bot's own screen, which people watch and can take over. ``browser.session.run_fenced`` refuses new calls
# during a takeover but does not stop a running one, so the lease is read again right before each automatic
# activation. A takeover between that read and Chrome acting on the command can still see one switch.
ACTIVATE_BOT_DESKTOP = "bot-desktop"


def _harness_daemon_is_cloud() -> bool:
    """True only when the live harness daemon says it drives a Browser Use cloud browser (it was started
    with that browser's id). Asked per call, after the harness has chosen or replaced its daemon; an
    unreachable or older daemon counts as not cloud."""
    from browser_harness import admin
    return admin.daemon_browser_kind() == "cloud"


def _activation_check(mode: str) -> Callable[[], bool]:
    if mode == ACTIVATE_IF_CLOUD:
        return _harness_daemon_is_cloud
    return (lambda: True) if mode in (ACTIVATE_ALWAYS, ACTIVATE_BOT_DESKTOP) else (lambda: False)


CREATED_TARGETS_ENV = "HERMES_BROWSER_CREATED_TARGETS_FILE"


def _record_target(log_path: str, tid: Any) -> None:
    if isinstance(tid, str) and tid:
        try:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"{tid}\n")
        except OSError:
            pass


def _owner_tabs(helpers: Any) -> tuple[Optional[str], set[str]] | None:
    # The daemon publishes this atomically before replying. A taken user tab can be current
    # but is never in created. A corrupt/unreadable snapshot is not an empty baseline.
    try:
        state = json.loads(helpers.ipc.state_path(helpers.NAME).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    if helpers.OWNER not in state:
        return None, set()
    owner = state[helpers.OWNER]
    if not isinstance(owner, dict):
        return None
    created, current = owner.get("created"), owner.get("current")
    if not isinstance(created, list) or not all(isinstance(tid, str) for tid in created):
        return None
    if current is not None and not isinstance(current, str):
        return None
    return current, set(created)


def _existing_pages(send: Callable[..., Any]) -> set[str] | None:
    # A missing (or stale) owners file cannot prove a cold start. Snapshot live IDs
    # under the allocation lock; a reused blank tab must never become a cleanup target.
    try:
        pages = send({"meta": "tabs"}).get("tabs")
    except (OSError, RuntimeError, ValueError):
        return None
    if not isinstance(pages, list) or not all(
        isinstance(page, dict) and isinstance(page.get("targetId"), str) for page in pages
    ):
        return None
    return {page["targetId"] for page in pages}


def _track_new_tabs(helpers: Any, log_path: str) -> Callable[..., Any]:
    # 0.1.16 allocates tabs inside the daemon, including on the first page command.
    # Only attribute a creation in this request, never the owner's whole set of tabs.
    from browser_harness import admin  # health: allow PLC0415 -- only the harness child needs admin; optional on older host Pythons

    send = helpers._send
    if not hasattr(helpers.ipc, "state_path"):  # older harness: creation goes through cdp
        return send
    owner_key = hashlib.sha256(helpers.OWNER.encode()).hexdigest()[:16]
    lock_path = helpers.ipc.state_path(helpers.NAME).with_suffix(f".{owner_key}.creation.lock")

    def tracked_send(req, *args, **kwargs):
        meta = req.get("meta")
        method = req.get("method")
        implicit = meta in ("current_tab", "session") or (
            isinstance(method, str) and not method.startswith("Target.") and not req.get("session_id"))
        if meta != "new_tab" and not implicit:
            return send(req, *args, **kwargs)

        # Two tasks may share a daemon AND owner. Serialize cold allocation against new_tab
        # across CLI processes using the harness's portable lock on a separate file.
        lock = admin._spawn_lock(helpers.NAME)
        lock.path = lock_path
        with lock:
            if lock.fd is None:
                raise TimeoutError("Browser tab allocation busy; no request sent")
            before = _existing_pages(send)
            result = {}
            try:
                result = send(req, *args, **kwargs)
                return result
            finally:
                # Even a failed screenshot or navigation can leave a new tab behind.
                explicit = result.get("target_id") if meta == "new_tab" else None
                if explicit and not req.get("reuse"):
                    _record_target(log_path, explicit)
                elif before is not None and (after := _owner_tabs(helpers)):
                    tid = explicit or after[0]
                    if isinstance(tid, str) and tid in after[1] and tid not in before:
                        _record_target(log_path, tid)

    return tracked_send


def make_cdp(cdp: Callable[..., Any], log_path: str) -> Callable[..., Any]:
    """Wrap ``cdp`` to append every ``Target.createTarget`` target ID to ``log_path``."""
    def tracked_cdp(method, *args, **kwargs):
        result = cdp(method, *args, **kwargs)
        if method == "Target.createTarget" and isinstance(result, dict):
            _record_target(log_path, result.get("targetId"))
        return result
    return tracked_cdp


def _agent_has_screen(lease_path: Optional[str], epoch: Optional[int] = None) -> bool:
    """``bots.desktop.lease._read`` for the harness interpreter, which cannot import it: no file means the agent
    holds the screen; an unknown, unreadable or corrupt lease means a person may. With *epoch*, also false once
    the screen changed hands since that epoch, even if the person has handed it back."""
    if not lease_path:
        return False
    try:
        with open(lease_path, encoding="utf-8-sig") as fh:
            record = json.load(fh)
    except FileNotFoundError:
        record = {"holder": "agent"}
    except (OSError, ValueError):
        return False
    return (isinstance(record, dict) and record.get("holder") == "agent"
            and (epoch is None or record.get("epoch", 0) == epoch))


def _yielding_cdp(cdp: Callable[..., Any], lease_path: Optional[str]) -> Callable[..., Any]:
    """``cdp`` for the helpers' own calls: activates no tab once the agent has lost the screen."""
    def yielding_cdp(method, **params):
        if method == "Target.activateTarget" and not _agent_has_screen(lease_path):
            return {}
        return cdp(method, **params)
    return yielding_cdp


def install(helpers: Any, activate: str = ACTIVATE_NEVER, lease_path: Optional[str] = None,
            lease_epoch: Optional[int] = None, shot_dir: Optional[str] = None, shot_log: Optional[str] = None) -> None:
    """Rebind the helpers on the ``browser_harness.helpers`` module before ``browser_harness.run`` star-imports
    them, so the agent's code, the harness's step tracer and recorder all see these. Activation is for
    browsers no human is watching (cloud), where a background tab only costs throttling and blank
    screenshots, and for the Bot Desktop, where it hides the agent's work behind a blank tab: new tabs and
    hidden tabs being captured are brought to the front, on the Bot Desktop navigated tabs too. On a user's own
    Chrome the harness deliberately leaves the visible tab alone. ``activate`` is an ``ACTIVATE_*`` mode;
    ``lease_path`` is the lease ``ACTIVATE_BOT_DESKTOP`` obeys; ``shot_dir`` is where a capture with no path goes,
    listed in ``shot_log`` (``make_capture_screenshot``), unless the screen changed hands since
    ``lease_epoch`` (None: no person can take this browser over)."""
    log_path = os.environ.get(CREATED_TARGETS_ENV, "")
    if log_path and callable(getattr(helpers, "cdp", None)):
        helpers.cdp = make_cdp(helpers.cdp, log_path)
        if callable(getattr(helpers, "_send", None)):
            helpers._send = _track_new_tabs(helpers, log_path)
    check = _activation_check(activate)
    # The agent's own raw cdp() calls stay as they are.
    cdp = _yielding_cdp(helpers.cdp, lease_path) if activate == ACTIVATE_BOT_DESKTOP else helpers.cdp
    if _is_harness_helper(helpers.capture_screenshot):
        helpers.capture_screenshot = make_capture_screenshot(cdp, helpers.current_tab, activate_hidden=check,
                                                             shot_dir=shot_dir, shot_log=shot_log,
                                                             may_publish=lambda: lease_epoch is None
                                                             or _agent_has_screen(lease_path, lease_epoch))
    new_tab = helpers.new_tab
    wrap_new_tab = activate != ACTIVATE_NEVER and _is_harness_helper(new_tab)
    if activate == ACTIVATE_BOT_DESKTOP and _is_harness_helper(helpers.goto_url):
        helpers.goto_url, new_tab = make_goto_url(helpers.goto_url, new_tab, cdp, helpers.current_tab)
    if wrap_new_tab:
        helpers.new_tab = make_new_tab(new_tab, cdp, activate=check)


_HARNESS_MODULE_ARGS = ["-m", "browser_harness.run"]


def harness_command(cmd: list[str], activate: str, pins: Optional[dict[str, Optional[str]]] = None,
                    shot_dir: Optional[str] = None, shot_log: Optional[str] = None,
                    fenced: bool = False) -> list[str]:
    """``python -m browser_harness.run`` as a launcher that installs these helpers first. The model's code
    still arrives untouched on stdin (no preamble shifting its traceback line numbers). This file is loaded
    by path: the harness interpreter has no Hermes checkout on sys.path. ``pins`` (``WorkspaceSnapshot.digests()``)
    are the workspace files a person approved: the harness and the daemon it starts then load exactly those bytes
    or do not run (``browser/harness_launcher.py``). ``fenced``: a person can take over this browser's screen."""
    if cmd[1:] != _HARNESS_MODULE_ARGS:
        return cmd
    # health: allow PLC0415 -- this file also loads inside the harness interpreter, which has no Hermes to import
    from browser import harness_launcher
    lease_path = lease_epoch = None
    if fenced or activate == ACTIVATE_BOT_DESKTOP:
        # health: allow PLC0415 -- only the parent process has Hermes to import
        from bots.desktop import lease
        lease_path = os.path.abspath(lease._path(None))  # the calling profile's; the harness may run in another cwd
        lease_epoch = lease.get().epoch
    return [cmd[0], "-c", harness_launcher.bootstrap("run", os.path.abspath(__file__), activate, pins, lease_path,
                                                     lease_epoch, shot_dir, shot_log)]
