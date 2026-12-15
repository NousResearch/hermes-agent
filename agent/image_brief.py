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

import copy
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from agent.i18n import t
from agent.image_gen_provider import VALID_ASPECT_RATIOS
from hermes_constants import get_hermes_home
from utils.files import atomic_json_write

STARTERS: tuple[str, ...] = ("poster", "social-post", "infographic", "product-shot", "banner")
FIELDS: dict[str, str] = {"shape": "shape", "text": "preserve_text", "ref": "reference", "starter": "starter"}
_LOCK_TIMEOUT_SECONDS = 10.0
_LOCK_HOLDERS: dict[str, threading.local] = {}
_LOCK_HOLDERS_GUARD = threading.Lock()


class BriefUnreadable(Exception):
    """The profile's brief file exists but cannot be read or is not a valid brief.

    Never treated as "no brief": a confirmed brief that went bad must keep generation closed until
    the user clears it explicitly (``/image brief clear``, ``DELETE /api/image-brief``)."""


def brief_path() -> Path:
    return get_hermes_home() / "image_brief.json"


def _validate(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise BriefUnreadable("not a JSON object")
    for key in FIELDS.values():
        if key in data and not isinstance(data[key], str):
            raise BriefUnreadable(f"{key} is not a string")
    confirmed = data.get("confirmed")
    # Plugins may leave model/size empty for provider defaults. Legacy pins predate provider_id.
    if "confirmed" in data and not (
        isinstance(confirmed, dict) and "size" in confirmed and "model" in confirmed
        and all(isinstance(v, str) for v in confirmed.values())
        and all(confirmed.get(k, "").strip() for k in ("provider", "shape"))
        and confirmed.get("provider_id", "legacy").strip()
    ):
        raise BriefUnreadable("confirmed is not a target")
    return data


def load_brief() -> dict[str, Any]:
    """The saved brief, or ``{}`` when none exists. Raises :class:`BriefUnreadable` when the file
    exists but cannot be read or parsed (writes are atomic, so that is damage, not a torn save)."""
    try:
        text = brief_path().read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:  # permission, a directory in the way, undecodable bytes
        raise BriefUnreadable(str(exc)) from exc
    try:
        return _validate(json.loads(text))
    except ValueError as exc:
        raise BriefUnreadable(str(exc)) from exc


@contextmanager
def _store_lock() -> Iterator[None]:
    """Cross-process lock for this profile's brief (``image_brief.json.lock`` beside it): the CLI,
    the dashboard/Desktop server and any other process on the same profile serialize their
    read-modify-write cycles here. One reentrancy tracker per lock file keeps multiplexed
    profiles independent."""
    from hermes_cli.auth import _file_lock  # health: allow PLC0415 -- heavy module; only brief writes need it

    path = brief_path()
    lock_path = path.with_name(path.name + ".lock")
    with _LOCK_HOLDERS_GUARD:
        holder = _LOCK_HOLDERS.setdefault(str(lock_path), threading.local())
    with _file_lock(lock_path, holder, _LOCK_TIMEOUT_SECONDS,
                    f"Timed out waiting for the image brief lock ({lock_path})"):
        yield


@contextmanager
def editing() -> Iterator[dict[str, Any]]:
    """Locked read-modify-write of the profile's brief: yields the current brief (``{}`` when none)
    and saves it atomically on a clean exit if it changed. An exception in the body saves nothing;
    an unreadable file raises :class:`BriefUnreadable` before the body runs (only clear may
    replace it)."""
    with _store_lock():
        brief = load_brief()
        before = copy.deepcopy(brief)
        yield brief
        if brief != before:
            save_brief(brief)


def save_brief(brief: dict[str, Any]) -> None:
    """Atomic write through a unique temp file (never a shared ``.tmp`` name). Callers that read
    first must hold the store lock: use :func:`editing`."""
    atomic_json_write(brief_path(), brief, indent=2, sort_keys=True)


def clear_brief() -> None:
    """Remove the brief under the store lock; works on an unreadable or malformed file too."""
    with _store_lock():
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


def _same_target(pinned: dict[str, Any], target: dict[str, Any]) -> bool:
    """Whether a confirmed pin still matches the resolved target. The backend is compared by its
    stable ``provider_id`` when either side carries one (a relabelled backend stays confirmed; a
    pin saved before ids existed must be reconfirmed once an id appears), else by its label."""
    provider_key = "provider_id" if pinned.get("provider_id") or target.get("provider_id") else "provider"
    return all(pinned.get(key, "") == target.get(key, "") for key in (provider_key, "model", "shape", "size"))


def plan(brief: dict[str, Any], caps: dict[str, Any]) -> dict[str, Any]:
    """Resolve the brief's intent against ``caps`` (``provider``, ``model``, ``shapes`` and an
    optional stable ``provider_id``, carried into the target only when caps supply one).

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
    if caps.get("provider_id"):
        target["provider_id"] = str(caps["provider_id"])
    confirmed = brief.get("confirmed")
    if confirmed:
        reason = None if _same_target(confirmed, target) else "backend_changed"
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
    backend: no automatic fallback may move it elsewhere. An unreadable file has no readable pin;
    :func:`generation_block` refuses it before any caller gets here."""
    if brief is None:
        try:
            brief = load_brief()
        except BriefUnreadable:
            return None
    pin = brief.get("confirmed")
    return pin if isinstance(pin, dict) else None


def generation_block(read_caps: Callable[[], dict[str, Any]]) -> Optional[str]:
    """Refusal text when a confirmed brief no longer matches the active backend, else None.

    ``read_caps`` is only called when a confirmed brief exists, so calls without one pay nothing.
    """
    return generation_decision(read_caps)[1]


def generation_decision(read_caps: Callable[[], dict[str, Any]]) -> tuple[Optional[dict], Optional[str]]:
    """Return the approved target and refusal from the same profile snapshot."""
    try:
        brief = load_brief()
    except BriefUnreadable:
        return None, ("The user's image brief could not be read, so whether it "
                "allows this render is unknown. Nothing was generated. Ask the user to check it with "
                "`/image brief` and run `/image brief clear` to start over before generating.")
    if brief.get("edited") and not brief.get("confirmed"):
        return None, ("The user's image brief was edited after it was confirmed and has not been confirmed "
                "again. Nothing was generated. Ask the user to review it with `/image brief` and run "
                "`/image brief confirm` (or `/image brief clear`) before generating.")
    if not brief.get("confirmed"):
        return None, None
    result = plan(brief, read_caps())
    if result["status"] != "needs_reconfirm":
        return pinned_target(brief), None
    old, new = brief["confirmed"], result["target"]
    return None, (f"The user's image brief was confirmed for {old.get('provider')} {old.get('model')} "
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
