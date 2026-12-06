"""Open grounded Finder documents through Launch Services without requesting activation."""
import json
import os
import stat
import subprocess
import time

from hermes_constants import get_hermes_home
from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_finder_state import FinderUnavailable, _core_foundation, _resource_bool
from terminal_backends.local import served_profile_child_env

# Resolve the handler once, then pin that app for the open so default-handler changes cannot
# redirect the request after policy checks. NSWorkspace queries do not send Automation events.
_INFO = '''ObjC.import("AppKit");
function run(argv) {
 const w=$.NSWorkspace.sharedWorkspace;
 const u=argv[1] ? $.NSURL.fileURLWithPath(argv[1]) : w.URLForApplicationToOpenURL($.NSURL.fileURLWithPath(argv[0]));
 if (!u || u.isNil()) throw Error("No default application for this file");
 const b=$.NSBundle.bundleWithURL(u), id=ObjC.unwrap(b.bundleIdentifier);
 const a=$.NSRunningApplication.runningApplicationsWithBundleIdentifier(id);
 const pids=[]; for(let i=0;i<a.count;i++) pids.push(Number(a.objectAtIndex(i).processIdentifier));
 return JSON.stringify({app:ObjC.unwrap(u.path),bundle:id,pids:pids,front:Number(w.frontmostApplication.processIdentifier)});
}'''
_TESTED = {"com.apple.TextEdit", "com.apple.Preview"}


def mode():
    from hermes_cli.config import load_config_readonly
    return (load_config_readonly().get("computer_use") or {}).get("background_file_open", "off")


def _run(argv):
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=10, check=False,
                          env=served_profile_child_env(target_home=get_hermes_home(), inherit_credentials=False))


def _info(path, app=""):
    result = _run(["/usr/bin/osascript", "-l", "JavaScript", "-e", _INFO, str(path), app])
    if result.returncode:
        raise FinderUnavailable("The file's receiving app could not be resolved; no foreground fallback is available.")
    return json.loads(result.stdout)


def _regular_document(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o111:
        raise FinderUnavailable("Open a regular document, not an executable, link or application package.")
    cf, raw = _core_foundation(), os.fsencode(path)
    url = cf.CFURLCreateFromFileSystemRepresentation(None, raw, len(raw), False)
    if not url:
        raise FinderUnavailable("The document's file identity is unavailable.")
    try:
        if _resource_bool(cf, url, "kCFURLIsAliasFileKey") is not False:
            raise FinderUnavailable("Finder aliases are not supported by background file opening.")
    finally:
        cf.CFRelease(url)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _matches(window, path):
    title = window.get("title", "")
    return title in (path.name, path.stem) or title.startswith(path.name + " – ")


def _dialog_error(backend, windows, path, previous):
    for window in windows:
        if window.get("title") or (window["pid"], window["window_id"], "") in previous:
            continue
        result = backend.call_tool("get_window_state", {"pid": window["pid"], "window_id": window["window_id"],
                                   "include_screenshot": False, "max_elements": 60, "max_depth": 4})
        texts = [e.get("label", "") for e in (result.get("structuredContent") or {}).get("elements", [])
                 if e.get("role") == "AXStaticText"]
        if any(path.name in text for text in texts):
            from bots.desktop.native import record_file_target
            record_file_target(window)
            return "The receiving app reported: " + " ".join(texts) + " No open was retried; inspect this dialog."
    return ""


def _observe(backend, path, handler, previous):
    deadline = time.monotonic() + 5
    while True:
        state = _info(path, handler["app"])
        if state["front"] in state["pids"]:
            return None, "The receiving app is foreground. Background opening was requested; do not retry."
        visible = [w for w in backend.list_windows() if w["pid"] in state["pids"] and not w.get("off_screen")]
        if error := _dialog_error(backend, visible, path, previous):
            return None, error
        windows = [w for w in visible if _matches(w, path)
                   and (w["pid"], w["window_id"], w.get("title")) not in previous]
        if len(windows) == 1:
            return windows[0], ""
        if time.monotonic() >= deadline:
            return None, "Open was sent once, but a unique document window was not found. It may have opened; inspect before retrying."
        time.sleep(.1)


def open_document(backend, path, action):
    policy = mode()
    if policy not in ("tested", "any"):
        raise FinderUnavailable("Background file opening is disabled for this profile.")
    try:
        identity = _regular_document(path)
        handler = _info(path)
        if policy == "tested" and handler["bundle"] not in _TESTED:
            raise FinderUnavailable("This default app has not been tested for background opening; no open was sent.")
        if handler["front"] in handler["pids"]:
            raise FinderUnavailable("The receiving app is your foreground app; opening a window there could interrupt your work. No open was sent.")
        if _regular_document(path) != identity:
            raise FinderUnavailable("The Finder document changed before opening; capture again.")
        windows = [w for w in backend.list_windows() if w["pid"] in handler["pids"]]
        if any(_matches(w, path) for w in windows):
            raise FinderUnavailable("The receiving app already has a similarly named document window. Capture it first; no open was sent.")
        previous = {(w["pid"], w["window_id"], w.get("title")) for w in windows}
        result = _run(["/usr/bin/open", "-g", "-a", handler["app"], str(path)])
        if result.returncode:
            return ActionResult(ok=False, action=action, code="file_open_unconfirmed", effect="unverifiable",
                                message="macOS did not confirm the background open. No retry was sent.")
        window, problem = _observe(backend, path, handler, previous)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        if isinstance(exc, FinderUnavailable):
            raise
        return ActionResult(ok=False, action=action, code="file_open_unconfirmed", effect="unverifiable",
                            message="Background open could not be confirmed. It may have been sent; inspect before retrying.")
    if window is None:
        return ActionResult(ok=False, action=action, code="file_open_unconfirmed", effect="unverifiable",
                            delivery_mode="background", message=problem)
    from bots.desktop.native import record_file_target
    record_file_target(window)
    backend._clear_active_target()  # Require a fresh capture before input to the receiving app.
    return ActionResult(ok=True, action=action, effect="dispatched", verified=False, delivery_mode="background",
                        message=f"Opened {path.name} with {window['app_name']} using macOS background opening. A matching window is available; capture it to verify contents. Apps may ignore background requests.",
                        meta={"route": "launch_services", "window": window, "file_contents_verified": False})
