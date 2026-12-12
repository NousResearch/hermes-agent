"""Read and move a macOS window without activating it or warping the cursor.

NSScreen and the mouse are Cocoa (bottom-left). System Events ``position`` is
top-left, which is what ``display_safety`` plans in. The first osascript
failure is remembered for this process: a missing Automation grant otherwise
stalls every later call for the timeout.
"""

from __future__ import annotations

import json
import logging
import subprocess
from typing import Any, Optional

from tools.computer_use.display_safety import CocoaDisplay, DesktopSurvey, Rect

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 3
_survey_failed = False

# Survey returns Cocoa displays + cursor, and the front window in AX top-left.
# Move sets that same top-left position. Neither call activates the app.
_SCRIPT = r"""
function run(argv) {
  ObjC.import("AppKit");
  var cmd = String(argv[0] || "");
  if (cmd === "survey") return survey(argv);
  if (cmd === "move") return move(argv);
  throw new Error("unknown command");
}
function num(value) { return Number(value); }
function resolve(appName, pid) {
  if (pid > 0) return {name: appName, pid: pid};
  if (appName.indexOf(".") < 0 || appName.indexOf(" ") >= 0) {
    return {name: appName, pid: 0};
  }
  try {
    var apps = $.NSRunningApplication
      .runningApplicationsWithBundleIdentifier(appName);
    if (apps.count > 0) {
      var app = apps.objectAtIndex(0);
      var label = ObjC.unwrap(app.localizedName);
      return {name: String(label || appName), pid: num(app.processIdentifier)};
    }
  } catch (err) {}
  return {name: appName, pid: 0};
}
function findProcess(se, appName, pid) {
  if (pid > 0) {
    try {
      var matched = se.processes.whose({unixId: pid});
      if (matched.length) return matched[0];
    } catch (err) {}
  }
  if (!appName) return null;
  try { return se.processes.byName(appName); } catch (err) { return null; }
}
function isImmovable(win) {
  var role = "", sub = "";
  try { role = String(win.role()); } catch (err) {}
  try { sub = String(win.subrole()); } catch (err) {}
  var blob = (role + " " + sub).toLowerCase();
  return blob.indexOf("sheet") >= 0 || blob.indexOf("dialog") >= 0;
}
function pair(value) {
  return [num(value[0]), num(value[1])];
}
function displays() {
  var screens = $.NSScreen.screens;
  var count = num(screens.count);
  var out = [];
  for (var i = 0; i < count; i++) {
    var screen = screens.objectAtIndex(i);
    var frame = screen.frame;
    var name = "display-" + i;
    try {
      var localized = ObjC.unwrap(screen.localizedName);
      if (localized) name = String(localized);
    } catch (err) {}
    out.push({
      name: name,
      x: num(frame.origin.x), y: num(frame.origin.y),
      w: num(frame.size.width), h: num(frame.size.height)
    });
  }
  var mouse = $.NSEvent.mouseLocation;
  return {displays: out, cursor: {x: num(mouse.x), y: num(mouse.y)}};
}
function survey(argv) {
  var resolved = resolve(String(argv[1] || ""), num(argv[2] || 0));
  var desktop = displays();
  var window = null;
  try {
    var proc = findProcess(Application("System Events"), resolved.name, resolved.pid);
    if (proc) {
      var wins = proc.windows();
      if (wins.length) {
        var win = wins[0];
        var pos = pair(win.position());
        var size = pair(win.size());
        window = {
          x: pos[0], y: pos[1], w: size[0], h: size[1],
          movable: !isImmovable(win)
        };
      }
    }
  } catch (err) { window = null; }
  return JSON.stringify({
    displays: desktop.displays, cursor: desktop.cursor, window: window
  });
}
function move(argv) {
  var resolved = resolve(String(argv[1] || ""), num(argv[2] || 0));
  var proc = findProcess(Application("System Events"), resolved.name, resolved.pid);
  if (!proc) throw new Error("no process");
  var wins = proc.windows();
  if (!wins.length) throw new Error("no window");
  var win = wins[0];
  if (isImmovable(win)) throw new Error("immovable");
  win.position = [num(argv[3]), num(argv[4])];
  win.size = [num(argv[5]), num(argv[6])];
  return "ok";
}
"""


def survey_desktop(app: str, pid: int) -> Optional[DesktopSurvey]:
    """Front window, displays, and cursor. None after a failed osascript.

    The failure sticks for this process so a pending Automation prompt cannot
    add a timeout to every later computer_use call.
    """
    global _survey_failed
    if _survey_failed:
        return None
    try:
        payload = _osascript("survey", app, str(max(pid, 0)))
        return _parse_survey(payload)
    except Exception as exc:
        _survey_failed = True
        logger.warning(
            "computer_use: cannot read displays to keep windows off the active "
            "one (%s). Grant Automation permission to control System Events, "
            "then start a new session.",
            exc,
            exc_info=True,
        )
        return None


def move_window(app: str, pid: int, rect: Rect) -> None:
    """Set the front window's AX position and size. Does not activate the app."""
    _osascript(
        "move", app, str(max(pid, 0)),
        str(rect.x), str(rect.y), str(rect.w), str(rect.h),
    )


def _osascript(*args: str) -> str:
    """Run the JXA helper. Raises on a non-zero exit or a timeout."""
    from hermes_platform.resolver import locate_command

    found = locate_command("osascript")
    if not found.found:
        raise FileNotFoundError("osascript")
    cmd = [found.command[0], "-l", "JavaScript", "-e", _SCRIPT, "--", *args]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=_TIMEOUT_SECONDS, check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "osascript failed").strip()
        raise RuntimeError(detail[:300])
    return proc.stdout.strip()


def _parse_survey(raw: str) -> DesktopSurvey:
    """Parse the survey JSON into a DesktopSurvey."""
    data = json.loads(raw)
    displays = tuple(_display(item) for item in data.get("displays") or [])
    cursor = data.get("cursor") or {}
    window = data.get("window")
    frame = None
    movable = True
    if isinstance(window, dict):
        frame = Rect(
            _num(window.get("x")), _num(window.get("y")),
            _num(window.get("w")), _num(window.get("h")),
        )
        movable = bool(window.get("movable", True))
    return DesktopSurvey(
        displays=displays,
        cursor=(_num(cursor.get("x")), _num(cursor.get("y"))),
        window=frame,
        movable=movable,
    )


def _display(item: dict[str, Any]) -> CocoaDisplay:
    """One display object from the survey JSON."""
    return CocoaDisplay(
        str(item.get("name") or ""),
        _num(item.get("x")), _num(item.get("y")),
        _num(item.get("w")), _num(item.get("h")),
    )


def _num(value: Any) -> int:
    """Round a JSON number. Missing or junk becomes 0."""
    try:
        return round(float(value))
    except (TypeError, ValueError):
        return 0
