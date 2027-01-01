"""``computer_use.foreground``: may the agent put a window in front of the user?

``allow`` (the default) keeps foreground delivery behind its own approval scope. ``deny`` keeps every input in
the background, whatever the approval mode: programs run there by default, an explicit foreground request is
refused before approval, and the driver's advice to retry in the foreground is taken out of its replies.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from hermes_cli.config import load_config_readonly

_RAISING_KEYS = ("bring_to_front", "raise_window")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NAMES_FOREGROUND = re.compile(r"foreground|bring_to_front", re.IGNORECASE)

_BACKGROUND_ROUTES = (
    "capture the window, then click by element index or by coordinate, or use set_value to fill a field, without "
    "delivery_mode, bring_to_front or raise_window. If the app ignores background input, tell the user which step is left."
)
_ESCALATION_HINT = (
    "The input likely did not land, and the foreground is off on this computer (computer_use.foreground). Try one "
    "other background route: " + _BACKGROUND_ROUTES
)


def foreground_allowed() -> bool:
    """False for ``deny`` and for any value that is not ``allow``: a typo must not put a window in front."""
    value = ((load_config_readonly() or {}).get("computer_use") or {}).get("foreground")
    return value is None or value is True or str(value).strip().lower() == "allow"


def resolve_delivery(action: str, args: dict[str, Any]) -> tuple[dict[str, Any], Optional[str]]:
    """*args* with the delivery mode a ``program`` gets by default, and the JSON refusal of a foreground request."""
    allowed = foreground_allowed()
    if action == "program" and args.get("delivery_mode") is None:
        args = {**args, "delivery_mode": "foreground" if allowed else "background"}
    asked = [key for key in _RAISING_KEYS if args.get(key)]
    if args.get("delivery_mode") == "foreground":
        asked.insert(0, "delivery_mode='foreground'")
    if allowed or not asked:
        return args, None
    return args, json.dumps({"ok": False, "action": action, "code": "foreground_denied", "error": (
        f"Nothing was sent: {', '.join(asked)} would bring a window in front of the user, and "
        f"computer_use.foreground does not allow that. Work in the background: {_BACKGROUND_ROUTES}")})


def without_foreground_advice(reply: dict[str, Any]) -> dict[str, Any]:
    """*reply*, minus what tells the model to retry in the foreground when the setting would refuse that."""
    return reply if foreground_allowed() else _strip(reply)


def _strip(reply: dict[str, Any]) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for key, value in reply.items():
        # Drivers spell the rung ``recommended`` (older) or ``target`` (0.76+).
        if key == "escalation" and isinstance(value, dict) and "foreground" in (
                value.get("recommended"), value.get("target")):
            continue
        if key == "recommended" and value == "foreground":
            continue
        if key == "verdict" and value.get("decision") == "escalate" and _NAMES_FOREGROUND.search(value["hint"]):
            value = {**_strip(value), "hint": _ESCALATION_HINT}
        elif key == "meta" and isinstance(value, dict):
            value = _strip(value)
        elif key in ("message", "summary") and isinstance(value, str):
            value = " ".join(s for s in _SENTENCE_END.split(value) if not _NAMES_FOREGROUND.search(s))
        kept[key] = value
    return kept
