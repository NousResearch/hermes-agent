"""Per-chat preapproved-only mode: run what is already authorized, refuse every other prompt at once.

A chat opts in with ``/approvals preapproved``; the profile's ``approvals.mode`` is not written. While it is
on, every point where Hermes would ask a person (the command, execute_code, write and plugin gates in
``approval.gate``, MCP consent in ``approval.prompt``, MCP elicitation forms, MCP connection changes,
protected-instruction writes) refuses instantly and records what it skipped. Authorizations given earlier
(allowlist, session or always grants) still apply, and every stricter rule (hardline, deny rules, unattended
deny) still runs first. A bypass (``/yolo``, ``approvals.mode: off``) does not lift the mode while it is on:
``approval.gate`` checks it before honouring one. ``/approvals <mode>`` ends it and prompts return.

Skipped targets are redacted before they are stored, cut or written into the model-facing refusal: the
report is shown in the chat and the refusal enters the transcript. The list keeps the latest
``_SKIPPED_MAX`` items; ``total`` counts every one, so a capped report says how many it left out.
A managed worker runs the turn in another process: it inherits the mode through its bootstrap and hands its
skipped items back in its result (``export`` / ``absorb``).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass

_SKIPPED_MAX = 50
_TARGET_MAX = 200
_KIND_MAX = 40
# The worker result carries the export as one bounded scalar (``agent.managed_worker._scalar``).
_EXPORT_MAX = 4096

_lock = threading.Lock()
_active: set[str] = set()
_skipped: dict[str, list[dict]] = {}
_total: dict[str, int] = {}


@dataclass(frozen=True)
class Skipped:
    """What a chat skipped: the latest ``_SKIPPED_MAX`` items and the count of every one."""
    items: tuple[dict, ...] = ()
    total: int = 0


def safe_target(target: str | None, *, is_command: bool = False) -> str:
    """The redacted, single-line, bounded form of *target*. Redaction runs before the cut, so a credential
    split at the boundary cannot leave a raw prefix behind."""
    # Lazy: approval.gate imports this module at top, and the redactor is only needed once a chat opts in.
    from agent.redact import redact_approval_display
    return " ".join(redact_approval_display(target or "", force=True, is_command=is_command).split())[:_TARGET_MAX]


def enable(session_key: str) -> bool:
    """Turn the mode on for *session_key*; True when it was off. Repeating it keeps what was skipped."""
    if not session_key:
        return False
    with _lock:
        if session_key in _active:
            return False
        _active.add(session_key)
        _skipped.setdefault(session_key, [])
        _total.setdefault(session_key, 0)
        return True


def disable(session_key: str) -> Skipped:
    """Turn the mode off for *session_key*; returns (and clears) what it skipped."""
    with _lock:
        _active.discard(session_key)
        return Skipped(tuple(_skipped.pop(session_key, [])), _total.pop(session_key, 0))


def is_active(session_key: str) -> bool:
    with _lock:
        return bool(session_key) and session_key in _active


def skipped(session_key: str) -> Skipped:
    with _lock:
        return Skipped(tuple(_skipped.get(session_key, [])), _total.get(session_key, 0))


def _record(session_key: str, items: list[dict], count: int) -> None:
    """Append under ``_lock``: the list keeps the latest items, the total counts all of them."""
    kept = _skipped.setdefault(session_key, [])
    kept.extend(items)
    del kept[:-_SKIPPED_MAX]
    _total[session_key] = _total.get(session_key, 0) + count


def refuse(session_key: str, *, kind: str, target: str) -> str | None:
    """``None`` when the mode is off; otherwise record the skipped item and return the refusal text
    addressed to the model."""
    if not is_active(session_key):
        return None
    shown = safe_target(target, is_command=kind == "command")
    with _lock:
        if session_key not in _active:
            return None
        _record(session_key, [{"kind": kind, "target": shown, "at": time.time()}], 1)
    return _refusal(kind, shown)


def refusal_text(kind: str, target: str) -> str:
    return _refusal(kind, safe_target(target))


def _refusal(kind: str, shown: str) -> str:
    return (f"BLOCKED: this chat runs only preapproved actions, so this {kind} ({shown}) was "
            "skipped without asking. The user has NOT approved it. Do NOT retry it or reach the same outcome "
            "another way; continue with what is allowed and list this as skipped in your reply.")


def transfer(old_key: str, new_key: str) -> None:
    """Carry the mode and its report when the conversation continues under a new id."""
    if not old_key or not new_key or old_key == new_key:
        return
    with _lock:
        if old_key not in _active:
            return
        _active.discard(old_key)
        _active.add(new_key)
        _record(new_key, _skipped.pop(old_key, []), _total.pop(old_key, 0))


def held(session_key: str) -> Skipped | None:
    """The chat's report while the mode is on; None when off. Pair with :func:`resume` across a boundary
    that clears session state but continues the same conversation (gateway ``/branch``)."""
    with _lock:
        if session_key not in _active:
            return None
        return Skipped(tuple(_skipped.get(session_key, [])), _total.get(session_key, 0))


def resume(session_key: str, report: Skipped | None) -> None:
    """Re-arm the mode under *session_key* with *report* (from :func:`held`); no-op for None."""
    if report is None or not session_key:
        return
    with _lock:
        _active.add(session_key)
        _skipped[session_key] = []
        _total[session_key] = 0
        _record(session_key, [dict(i) for i in report.items], report.total)


def export(session_key: str) -> str | None:
    """A managed worker's skipped items as one bounded JSON string for its result frame; None when the
    mode is off. Oldest items are dropped to fit; the total still counts them."""
    if not is_active(session_key):
        return None
    report = skipped(session_key)
    items = [{"kind": str(i["kind"]), "target": str(i["target"])} for i in report.items]
    encoded = json.dumps({"total": report.total, "items": items}, ensure_ascii=False)
    while len(encoded) > _EXPORT_MAX and items:
        items.pop(0)
        encoded = json.dumps({"total": report.total, "items": items}, ensure_ascii=False)
    return encoded


def absorb(session_key: str, exported: object) -> None:
    """Owner side of :func:`export`: add a worker's skipped items to this chat's report. Malformed input is
    ignored; targets are redacted again here, since the owner shows them in the chat."""
    if not isinstance(exported, str) or not session_key:
        return
    try:
        data = json.loads(exported)
    except ValueError:
        return
    if not isinstance(data, dict) or not isinstance(data.get("items"), list) or type(data.get("total")) is not int:
        return
    items = [{"kind": i["kind"][:_KIND_MAX], "target": safe_target(i["target"]), "at": time.time()}
             for i in data["items"][-_SKIPPED_MAX:]
             if isinstance(i, dict) and isinstance(i.get("kind"), str) and isinstance(i.get("target"), str)]
    with _lock:
        if session_key in _active:
            _record(session_key, items, max(data["total"], len(items)))


def format_skipped(report: Skipped) -> str:
    """One line per skipped item, for the slash-command reply; says how many a capped list left out."""
    if not report.total:
        return "Skipped while preapproved-only: none."
    lines = [f"Skipped while preapproved-only ({report.total}):"]
    lines += [f"  - {item['kind']}: {item['target']}" for item in report.items]
    if (hidden := report.total - len(report.items)) > 0:
        lines.append(f"  ... and {hidden} earlier item(s) not kept; only the latest {len(report.items)} are listed.")
    return "\n".join(lines)
