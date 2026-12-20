"""Schema for the generic `computer_use` tool (model-facing; value is byte-frozen —
the schema goes to the model every turn, so prompt-cache parity depends on it).

Model-agnostic: any tool-calling model can drive this. Vision-capable models
should prefer `capture(mode='som')` then `click(element=N)` — much more reliable
than pixel coordinates, which remain supported for models trained on them.
"""

from __future__ import annotations

from typing import Any, Dict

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
    props["action"] = {**props["action"], "enum": [*props["action"]["enum"], "program"]}
    props["code"] = {
        "type": "string",
        "description": (
            "program: after window capture prefer short JS batches with capture_after=true. "
            "JSON state persists; emit(value), find(text) searches elements by label/role. "
            "Queue up to 16 inputs: click(x,y), press(index) first only, key(chord), type(text), "
            "scroll(dir,n), drag(x,y,x2,y2), step({action,...}). No I/O. Example: key('ctrl+a');type('Notes')."
        ),
    }
    return {"parameters": {**COMPUTER_USE_SCHEMA["parameters"], "properties": props}}
