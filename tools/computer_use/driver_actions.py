"""computer_use actions that each map onto one driver tool: listings, the clipboard, region zoom and app menus.

``ACTIONS`` holds the ``_ActionSpec`` fields ``tool.py`` adds to its dispatch table."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import partial
from typing import Any, Optional

from tools.computer_use.backend import ActionResult


_ZOOM_CLICKS = frozenset({"click", "double_click", "right_click", "middle_click"})
# The menu twins of tool._BLOCKED_KEY_COMBOS, plus power off. English labels only. "Restart" and a longer
# "Shut Down ..." are ordinary app commands (a notebook's Kernel menu), so those count only in the Apple menu.
_SYSTEM_MENU = re.compile(r"log ?out\b|empty (the )?(trash|(recycle )?bin)\b|(lock( screen)?|shut ?down|power off|reboot)$")
_APPLE_MENU = re.compile(r"log ?out\b|lock screen|restart|shut ?down")


def _menu_label(label: Any) -> str:
    """As the user reads it: no accelerator marks, invisible characters or trailing dots."""
    text = "".join(ch for ch in str(label) if ch not in "&_" and unicodedata.category(ch) != "Cf")
    return " ".join(text.casefold().split()).rstrip(".\u2026 ")


def reject_unsafe(action: str, args: dict[str, Any]) -> Optional[str]:
    """JSON error for input refused at every approval level, else None. Runs before the approval prompt."""
    if args.get("from_zoom") and action not in _ZOOM_CLICKS:
        return json.dumps({"ok": False, "action": action, "code": "unsupported_action",
                           "error": "from_zoom works for a single click only. Use full-window coordinates here."})
    path = args.get("menu_path")
    if action == "invoke_menu" and isinstance(path, list):
        labels = [_menu_label(label) for label in path]
        blocked = _APPLE_MENU if labels[:1] in (["apple"], ["\uf8ff"]) else _SYSTEM_MENU
        if hit := next((raw for raw, label in zip(path, labels) if blocked.match(label) or _SYSTEM_MENU.match(label)), None):
            return json.dumps({"error": f"blocked menu command: {hit!r}",
                               "hint": "Logging out, locking, powering off and emptying the trash are hard-blocked."})
    return None


def _do_listing(backend, action, args, key, **_):
    return json.dumps({key: (items := getattr(backend, action)()), "count": len(items)})


def _plain_response(res: ActionResult) -> str:
    """No verify/escalate verdict: these change nothing in a window, so there is no next delivery rung to try."""
    refusal = res.meta.get("refusal")
    code = res.code or res.meta.get("error_code") or (refusal.get("code") if isinstance(refusal, dict) else None)
    return json.dumps({"ok": res.ok, "action": res.action, **{k: v for k, v in (("message", res.message), ("code", code)) if v},
                       **{k: res.meta[k] for k in ("types", "text") if k in res.meta}})


def _do_clipboard_read(backend, action, args, **_):
    return _plain_response(backend.clipboard_read())


def _clipboard_value(args: dict[str, Any]) -> dict[str, Any]:
    """The values given, for the prompt and the write alike. Some models fill unused fields with "", which counts only
    as empty text when nothing else is given."""
    given = {k: args[k] for k in ("text", "image_path", "file_path") if args.get(k)}
    return given or {k: "" for k in ("text",) if args.get(k) == ""}


def _do_clipboard_write(backend, action, args, **_):
    if len(given := _clipboard_value(args)) != 1:
        return json.dumps({"error": "clipboard_write takes exactly one of text, image_path or file_path"})
    return _plain_response(backend.clipboard_write(**given))


def _summarize_clipboard_write(action: str, args: dict[str, Any], fg: str) -> str:
    return "replace the clipboard with " + " and ".join(
        f"{k.removesuffix('_path')} {str(v)[:200 if k != 'text' else 60]!r}{'...' * (k == 'text' and len(str(v)) > 60)}"
        for k, v in _clipboard_value(args).items())


def _do_zoom(backend, action, args, fence=lambda: None, **_):
    region = args.get("region")
    if not (isinstance(region, list) and len(region) == 4 and all(type(v) in (int, float) for v in region)
            and region[0] < region[2] and region[1] < region[3]):
        return json.dumps({"error": "zoom requires region [x1, y1, x2, y2] in captured pixels, with x1 < x2 and y1 < y2"})
    res = backend.zoom(tuple(region))
    fence()  # before the crop is written to disk or sent anywhere
    if isinstance(res, ActionResult):
        return _plain_response(res)
    from tools.computer_use.tool import _capture_response  # health: allow PLC0415 -- tool.py imports this module
    return _capture_response(res)  # no session_id: a crop must not stand in for the full frame in screenshot dedup


def _do_invoke_menu(backend, action, args, **delivery):
    path = args.get("menu_path")
    if not (isinstance(path, list) and path and all(isinstance(label, str) and label.strip() for label in path)):
        return json.dumps({"error": 'invoke_menu requires menu_path, e.g. ["File", "Export", "PDF…"]'})
    return backend.invoke_menu(path, **delivery)


ACTIONS: dict[str, dict[str, Any]] = {
    "list_apps": dict(handler=partial(_do_listing, key="apps")),
    "list_windows": dict(handler=partial(_do_listing, key="windows")),
    # A read, but approved like input: the clipboard often holds the password the user copied last.
    "clipboard_read": dict(handler=_do_clipboard_read, destructive=True,
                           summarize=lambda a, args, fg: "read the clipboard (whatever was copied last)"),
    "clipboard_write": dict(handler=_do_clipboard_write, destructive=True, summarize=_summarize_clipboard_write),
    "zoom": dict(handler=_do_zoom),
    "invoke_menu": dict(handler=_do_invoke_menu, input=True, destructive=True,
                        summarize=lambda a, args, fg: f"menu {' > '.join(map(str, args.get('menu_path') or []))!r}{fg}"),
}
