"""Per-chat preapproved-only mode: run what is already authorized, refuse every other prompt at once.

A chat opts in with ``/approvals preapproved``; the profile's ``approvals.mode`` is not written. While it is
on, every point where Hermes would ask a person (the command, execute_code, write and plugin gates in
``approval.gate``, MCP consent in ``approval.prompt``, protected-instruction writes) refuses instantly and
records what it skipped. Authorizations given earlier (allowlist, session or always grants) still apply,
and every stricter rule (hardline, deny rules, unattended deny) still runs first, so the mode only ever
turns a prompt into a refusal. ``/approvals manual`` (or any other mode) ends it and prompts return.
"""

from __future__ import annotations

import threading
import time

_SKIPPED_MAX = 50

_lock = threading.Lock()
_active: set[str] = set()
_skipped: dict[str, list[dict]] = {}


def enable(session_key: str) -> None:
    """Turn the mode on for *session_key* and start a fresh skipped list."""
    if not session_key:
        return
    with _lock:
        _active.add(session_key)
        _skipped[session_key] = []


def disable(session_key: str) -> list[dict]:
    """Turn the mode off for *session_key*; returns (and clears) what it skipped."""
    with _lock:
        _active.discard(session_key)
        return _skipped.pop(session_key, [])


def is_active(session_key: str) -> bool:
    with _lock:
        return bool(session_key) and session_key in _active


def skipped(session_key: str) -> list[dict]:
    with _lock:
        return list(_skipped.get(session_key, []))


def refuse(session_key: str, *, kind: str, target: str) -> str | None:
    """``None`` when the mode is off; otherwise record the skipped item and return the refusal text
    addressed to the model."""
    with _lock:
        if not session_key or session_key not in _active:
            return None
        items = _skipped.setdefault(session_key, [])
        items.append({"kind": kind, "target": (target or "")[:200], "at": time.time()})
        del items[:-_SKIPPED_MAX]
    return refusal_text(kind, target)


def refusal_text(kind: str, target: str) -> str:
    return (f"BLOCKED: this chat runs only preapproved actions, so this {kind} ({(target or '')[:200]}) was "
            "skipped without asking. The user has NOT approved it. Do NOT retry it or reach the same outcome "
            "another way; continue with what is allowed and list this as skipped in your reply.")


def format_skipped(items: list[dict]) -> str:
    """One line per skipped item, for the slash-command reply."""
    if not items:
        return "Skipped while preapproved-only: none."
    lines = [f"Skipped while preapproved-only ({len(items)}):"]
    lines += [f"  - {item['kind']}: {item['target']}" for item in items]
    return "\n".join(lines)
