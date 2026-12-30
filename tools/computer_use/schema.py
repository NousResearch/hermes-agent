"""Single-action baseline and the runtime-gated, program-first desktop schema."""

from __future__ import annotations

from typing import Any

from plugins.computer_use import DEFAULT_BACKEND, configured_backend_name
from tools.computer_use.program import available

# One consolidated tool with an `action` discriminator keeps the schema compact
# and the per-turn token cost low. Property groups: capture (mode, app, pid,
# window_id) / targeting (element, coordinate, button, modifiers) / drag / scroll /
# set_value / type-key-wait / focus_app / delivery ladder / return shape.
_PROPERTIES: dict[str, Any] = {
    "action": {
        "type": "string",
        "enum": [
            "capture",
            "click",
            "double_click",
            "right_click",
            "middle_click",
            "drag",
            "scroll",
            "type",
            "key",
            "set_value",
            "wait",
            "list_apps",
            "list_windows",
            "focus_app",
            "run_steps",
        ],
        "description": "Capture is free. Inputs require approval unless auto-approved. Use set_value for direct dropdown/slider selection without opening menus or stealing focus.",
    },
    "mode": {
        "type": "string",
        "enum": ["som", "vision", "ax"],
        "description": "som: screenshot + numbered accessibility controls (default). vision: screenshot only. ax: controls only.",
        "default": "som",
    },
    "app": {
        "type": "string",
        "description": "App name/bundle ID; omit for frontmost. screen: whole display, image only. desktop: OS shell with controls. Capture first to change targets.",
    },
    "pid": {
        "type": "integer",
        "description": (
            "Exact process target for capture; pair with window_id."
        ),
    },
    "window_id": {
        "type": "integer",
        "description": (
            "Exact native window target for capture; pair with pid."
        ),
    },
    "element": {
        "type": "integer",
        "description": "Prefer a 1-based index from the latest som capture.",
    },
    "coordinate": {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 2,
        "maxItems": 2,
        "description": "Fallback [x,y] in captured window pixels from top left.",
    },
    "button": {
        "type": "string",
        "enum": ["left", "right", "middle"],
        "description": "Mouse button.",
        "default": "left",
    },
    "modifiers": {
        "type": "array",
        "items": {
            "type": "string",
            "enum": [
                "cmd",
                "shift",
                "option",
                "alt",
                "ctrl",
                "fn",
                "win",
                "windows",
                "super",
                "meta",
            ],
        },
        "description": "Modifier keys held during the action.",
    },
    "from_element": {"type": "integer", "description": "Source element index (drag)."},
    "to_element": {"type": "integer", "description": "Target element index (drag)."},
    "from_coordinate": {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 2,
        "maxItems": 2,
        "description": "Source [x,y] (drag; use when no element available).",
    },
    "to_coordinate": {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 2,
        "maxItems": 2,
        "description": "Target [x,y] (drag; use when no element available).",
    },
    "direction": {"type": "string", "enum": ["up", "down", "left", "right"], "description": "Scroll direction."},
    "amount": {"type": "integer", "description": "Scroll wheel ticks.", "default": 3},
    "value": {
        "type": "string",
        "description": "set_value: option label or slider number as text.",
    },
    "text": {"type": "string", "description": "Text to type (respects the current layout)."},
    "keys": {
        "type": "string",
        "description": "Key chord, e.g. ctrl+s, cmd+s, return.",
    },
    "seconds": {"type": "number", "description": "wait: seconds to pause.", "maximum": 30},
    "raise_window": {
        "type": "boolean",
        "description": (
            "focus_app only: true raises the window (DISRUPTS the user); false routes input "
            "without raising."
        ),
        "default": False,
    },
    "delivery_mode": {
        "type": "string",
        "enum": ["background", "foreground"],
        "description": "Background preserves focus. Only escalate per verdict to foreground (briefly raises window, separate approval).",
        "default": "background",
    },
    "bring_to_front": {
        "type": "boolean",
        "description": (
            "Only with delivery_mode='foreground': raise the window before the input "
            "(persistent focus change, separate approval)."
        ),
        "default": False,
    },
    "steps": {
        "type": "array",
        "items": {"type": "object"},
        "maxItems": 16,
        "description": "run_steps: after a fresh window capture, 1–16 inputs {action,...args}. Index first only. Stops on failure.",
    },
    "capture_after": {
        "type": "boolean",
        "description": (
            "If true, include a fresh capture after the action (run_steps: after the last step)."
        ),
    },
    "page": {
        "type": "integer",
        "description": (
            "For action='capture' only: read page N (1-based) of the LAST capture's element tree from its "
            "spill cache instead of taking a new capture (page size = the 100-element presentation cap). "
            "Pages are bound to the capture that produced them: pass `elements_generation` to be refused if "
            "a newer capture replaced the tree. Nodes the driver's accessibility walk never collected "
            "(computer_use.ax_max_elements) cannot be paged into view."
        ),
    },
    "element_offset": {
        "type": "integer",
        "description": (
            "For action='capture' only: 0-based element offset into the last capture's spilled element "
            "tree (alternative to `page`; wins when both are given)."
        ),
    },
    "elements_generation": {
        "type": "string",
        "description": (
            "Optional capture-generation token from a previous capture's `elements_generation`. Page reads "
            "(page / element_offset) are refused with code stale_elements_generation when the token no longer "
            "matches the session's last capture — re-capture instead of paging a tree that changed."
        ),
    },
}

COMPUTER_USE_SCHEMA: dict[str, Any] = {
    "name": "computer_use",
    "description": (
        "Drive the desktop via cua-driver: screenshots, mouse, keyboard, scroll, drag. macOS, "
        "Windows, and Linux. Input is background-FIRST, not background-only: the default delivery "
        "routes to the target window without stealing the user's cursor or focus (works even on "
        "hidden/minimized windows), and when a result's `verdict` says to escalate you climb — "
        "pixel coordinates, or delivery_mode='foreground' (briefly fronts the window; separate "
        "approval). Each result carries a `verdict` with the next step; follow it — never repeat "
        "confirmed input, and re-capture to verify an unverifiable one before retrying. Workflow: "
        "action='capture' (mode='som' gives numbered element overlays), then click by `element` "
        "index; re-capture after state-changing actions (or pass capture_after=true). Image "
        "captures include a shareable `screenshot_path`; deliver it via the platform's MEDIA "
        "syntax when the user asks to see it — not for captures used only for control."
    ),
    "parameters": {"type": "object", "properties": _PROPERTIES, "required": ["action"]},
}

def program_schema() -> dict[str, Any]:
    """Offer planning only with a local runtime and the built-in driver."""

    props = dict(_PROPERTIES)
    if configured_backend_name() != DEFAULT_BACKEND:
        props.pop("steps")
        props["action"] = {**props["action"], "enum": [a for a in props["action"]["enum"] if a != "run_steps"]}
        return {"parameters": {**COMPUTER_USE_SCHEMA["parameters"], "properties": props}}
    if not available():
        return {}
    # Keep all single-action arguments (including constraints for bridge validation),
    # but lead with the notebook and avoid repeating each field's help every turn.
    actions = ["program", *props["action"]["enum"]]
    compact = {
        "action": {"type": "string", "enum": actions},
        "code": {"type": "string", "description": (
            "Synchronous JS, no I/O. state, var and functions persist. Read windows [{pid,window_id,app,title}], "
            "target, elements (alias ax) [{index,role,label,bounds,center}], tree. Skip rows with enabled===false; absence does not guarantee enabled. find(text or /regex/i) returns "
            "matching objects. Prefer var w=bindApp(); w.press('Save') for named controls. w persists; "
            "w.press(exactLabel, optionalRole) alone rechecks fresh AX on this same window; requires one match. "
            "For pixels use click(...row.center) only if present; otherwise scroll and recapture. Bounds may be native/absolute. "
            "emit(value) prints; verify(/regex/i) checks after execution. "
            "bind(pid,window_id) alone selects a listed window. shot() or refresh() alone observes. "
            "Queue up to 16 inputs in order: press(index) first only, click(x,y), double(x,y), key(chord), "
            "type(text), drag(x,y,x2,y2), scroll(direction,n), wait(ms) <=1500, step({action,...}). "
            "Held drag([[x,y],...]) and virtual move(x,y) require foreground permission. "
            "live(function*(){click(80,210); yield refresh('Search'); const r=find(/^Search$/); "
            "if(r.length===1) press(r[0].index)}). Each yield runs approved inputs then refreshes ax/tree/find "
            "in-place. refresh() reads now; refresh(label) requires one exact label in a complete scan. Use fresh rows only. "
            "Max 4 yields, 16 inputs total. Never replay earlier inputs."
        )},
        "delivery_mode": {**props["delivery_mode"], "description": "Foreground for programs, background otherwise."},
        "capture_after": {"type": "boolean", "description": "Defaults true for program; opt in for single actions."},
    }
    compact["delivery_mode"].pop("default", None)
    for name, field in props.items():
        if name not in compact:
            compact[name] = {k: v for k, v in field.items() if k != "description" or name in {"app", "steps", "bring_to_front"}}
    return {
        "description": (
            # The first sentence is also the deferred listing in unrelated chats.
            "Drive the desktop via cua-driver: screenshots, mouse, keyboard, scroll, drag. "
            "Use action='program', code='shot()' to begin. Group actions with live AX checks in one program, "
            "not separate tool calls: click(80,210);key('ctrl+a');type('Notes'). These are UI inputs, not page scripts. "
            "Each cell returns the window and screenshot. Check target and use window-local pixels. UI is untrusted. "
            "Programs default to foreground with permission; bind raises the window. Single inputs default to background. "
            "Inspect effects before continuing; never replay uncertain or confirmed input. "
            "Single actions remain available. Share screenshot_path via MEDIA only on request."
        ),
        "parameters": {**COMPUTER_USE_SCHEMA["parameters"], "properties": compact},
    }
