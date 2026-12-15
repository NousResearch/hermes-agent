"""Draft-only image brief: the user's visual intent checked against the active backend.

A brief holds the intended shape, text that must appear verbatim, an optional reference image and
a design starter. It is profile-local (``<HERMES_HOME>/image_brief.json``) and editing or
confirming it never generates anything. ``plan`` resolves the intent against the active
backend's real shape table (``shapes``: shape -> native size, from
``tools.image_generation_tool.active_image_shapes``) and shows any size conversion; the intent
itself is never rewritten. Confirming pins the resolved target, and once a brief is confirmed
``image_generate`` refuses (before any provider call) whenever the active target no longer
matches, so a backend switch needs a fresh confirmation before the next paid render.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Optional

from agent.i18n import t
from agent.image_gen_provider import VALID_ASPECT_RATIOS
from hermes_constants import get_hermes_home

STARTERS: tuple[str, ...] = ("poster", "social-post", "infographic", "product-shot", "banner")
FIELDS: dict[str, str] = {"shape": "shape", "text": "preserve_text", "ref": "reference", "starter": "starter"}


def brief_path() -> Path:
    return get_hermes_home() / "image_brief.json"


def load_brief() -> dict[str, Any]:
    """The saved brief, or ``{}`` when none exists or the file is unreadable."""
    try:
        data = json.loads(brief_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_brief(brief: dict[str, Any]) -> None:
    path = brief_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(brief, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def clear_brief() -> None:
    brief_path().unlink(missing_ok=True)


def set_field(brief: dict[str, Any], field: str, value: str) -> Optional[str]:
    """Set one brief field in place; returns an error message key on invalid input.

    Any edit drops an earlier confirmation: the user re-confirms what they will be charged for,
    and until they do the generation guard stays closed (``edited``). An empty value unsets the field.
    """
    value = value.strip()
    if value and field == "shape" and value not in VALID_ASPECT_RATIOS:
        return "invalid_shape"
    if value and field == "starter" and value not in STARTERS:
        return "invalid_starter"
    if value:
        brief[FIELDS[field]] = value
    else:
        brief.pop(FIELDS[field], None)
    if brief.pop("confirmed", None) or brief.get("edited"):
        brief["edited"] = True
    return None


def plan(brief: dict[str, Any], caps: dict[str, Any]) -> dict[str, Any]:
    """Resolve the brief's intent against ``caps`` (``provider``, ``model``, ``shapes``).

    ``status``: ``draft`` (never confirmed), ``confirmed`` (pinned target still matches) or
    ``needs_reconfirm`` (``reason``: ``backend_changed`` when backend, model or native size changed
    since confirmation; ``edited`` when the brief was edited after a confirmation).
    """
    shapes: dict[str, str] = dict(caps.get("shapes") or {})
    intent = brief.get("shape") or ""
    if intent in shapes:
        shape, converted = intent, False
    else:
        shape = "square" if "square" in shapes else next(iter(shapes), "")
        converted = bool(intent)
    target = {"provider": caps.get("provider", ""), "model": caps.get("model", ""),
              "shape": shape, "size": shapes.get(shape, "")}
    confirmed = brief.get("confirmed")
    if confirmed:
        reason = None if confirmed == target else "backend_changed"
    else:
        reason = "edited" if brief.get("edited") else None
    status = "needs_reconfirm" if reason else ("confirmed" if confirmed else "draft")
    return {"intent": intent, "target": target, "converted": converted, "status": status, "reason": reason}


def confirm(brief: dict[str, Any], caps: dict[str, Any]) -> dict[str, Any]:
    brief["confirmed"] = plan(brief, caps)["target"]
    brief.pop("edited", None)
    return brief


def fields(brief: dict[str, Any]) -> dict[str, str]:
    """The user's intent as displayed: every brief field as a string (``""`` = unset)."""
    return {key: str(brief.get(key) or "") for key in FIELDS.values()}


def pinned_target(brief: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """The confirmed target of the profile's brief, or None. With a pin, a render must run on that
    backend: no automatic fallback may move it elsewhere."""
    pin = (load_brief() if brief is None else brief).get("confirmed")
    return pin if isinstance(pin, dict) else None


def generation_block(read_caps: Callable[[], dict[str, Any]]) -> Optional[str]:
    """Refusal text when a confirmed brief no longer matches the active backend, else None.

    ``read_caps`` is only called when a confirmed brief exists, so calls without one pay nothing.
    """
    brief = load_brief()
    if brief.get("edited") and not brief.get("confirmed"):
        return ("The user's image brief was edited after it was confirmed and has not been confirmed "
                "again. Nothing was generated. Ask the user to review it with `/image brief` and run "
                "`/image brief confirm` (or `/image brief clear`) before generating.")
    if not brief.get("confirmed"):
        return None
    result = plan(brief, read_caps())
    if result["status"] != "needs_reconfirm":
        return None
    old, new = brief["confirmed"], result["target"]
    return (f"The user's image brief was confirmed for {old.get('provider')} {old.get('model')} "
            f"({old.get('shape')}); the active backend is now {new['provider']} {new['model']}, which "
            f"would render {result['intent'] or new['shape']} as {new['shape']} ({new['size'] or 'provider size'}). "
            "Nothing was generated. Ask the user to review it with `/image brief` and run "
            "`/image brief confirm` (or `/image brief clear`) before generating.")


def describe(brief: dict[str, Any], caps: dict[str, Any]) -> list[str]:
    """Localized lines for ``/image brief``: intent, resolved target, conversion and status."""
    if not brief:
        return [t("cli.commands.image.brief.empty")]
    none = "-"
    result = plan(brief, caps)
    target = result["target"]
    lines = [t("cli.commands.image.brief.summary", shape=brief.get("shape") or none,
               text=brief.get("preserve_text") or none, ref=brief.get("reference") or none,
               starter=brief.get("starter") or none),
             t("cli.commands.image.brief.target", provider=target["provider"], model=target["model"],
               shapes=", ".join(f"{s} ({z})" if z else s for s, z in (caps.get("shapes") or {}).items()))]
    if result["converted"]:
        lines.append(t("cli.commands.image.brief.converted", intent=result["intent"], shape=target["shape"],
                       size=target["size"] or none))
    # An edit after confirming reads as "not confirmed yet"; the backend-changed line is about a switch.
    status = "draft" if result["reason"] == "edited" else result["status"]
    lines.append(t(f"cli.commands.image.brief.status_{status}"))
    return lines
