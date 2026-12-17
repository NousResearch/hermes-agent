"""Recover lessons from older sessions the user picks (``/refine --from``).

The picked sessions are checked twice: once for the preview (title, size, rough input cost, why a
session is left out) and again when the review starts, so a session deleted, hidden or moved out of
the profile in between never reaches the reviewer. The sessions that pass are replayed as bounded
text excerpts into ONE review fork that stages every memory/skill write for approval
(``/memory pending``, ``/skills pending``) under one batch label, whatever ``write_approval`` says.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, Optional

#: Bounded replay: each session's excerpt keeps its newest text up to this many characters.
SESSION_CHAR_BUDGET = 24_000
MAX_SESSIONS = 8

RECOVERY_FOCUS = (
    "The conversation above is a set of excerpts from older sessions the user selected, not the current chat. "
    "Recover durable lessons from them. Reconcile across sessions: when several sessions show the same fix, "
    "preference or procedure, save it ONCE. When sessions disagree about the same point, do not save either "
    "version: name the conflict and the sessions involved in your final reply so the user can decide. "
    "Every write you make is staged for the user's approval."
)


@dataclass(frozen=True, slots=True)
class SourceCheck:
    """One picked session: ``excluded`` is the reason it is left out, ``None`` when it contributes."""
    ref: str
    session_id: str = ""
    title: str = ""
    started_at: float = 0.0
    messages: int = 0
    tokens: int = 0
    excluded: Optional[str] = None


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    text = str(content or "").strip()
    calls = message.get("tool_calls") or []
    names = [((c.get("function") or {}).get("name") or "") for c in calls if isinstance(c, dict)]
    if names:
        text = f"{text} [called: {', '.join(n for n in names if n)}]".strip()
    return text


def _excerpt(messages: list[dict[str, Any]], budget: int = SESSION_CHAR_BUDGET) -> str:
    """The session as ``role: text`` lines, newest kept when it exceeds ``budget`` characters."""
    lines = [f"{m.get('role')}: {t}" for m in messages
             if m.get("role") in {"user", "assistant", "tool"} and (t := _text(m))]
    out, used = [], 0
    for line in reversed(lines):
        if used + len(line) > budget:
            out.append("[earlier messages omitted]")
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(reversed(out))


def _check(db: Any, ref: str, *, profile: Optional[str], current_session_id: Optional[str]
           ) -> tuple[SourceCheck, list[dict[str, Any]]]:
    from agent.model_metadata import estimate_tokens_rough
    session_id = db.resolve_session_id(ref) if ref else None
    row = db.get_session(session_id) if session_id else None
    if not session_id or row is None:
        return SourceCheck(ref, excluded="not found in this profile (deleted or never existed)"), []
    head = SourceCheck(ref, session_id=session_id, title=str(row.get("title") or ""),
                       started_at=float(row.get("started_at") or 0.0))
    owner = row.get("profile_name")
    if profile and owner and owner != profile:
        return replace(head, excluded=f"belongs to profile {owner}"), []
    if row.get("hidden"):
        return replace(head, excluded="hidden session"), []
    if session_id == current_session_id:
        return replace(head, excluded="this chat (use /refine without --from)"), []
    messages = db.get_messages_as_conversation(session_id, include_ancestors=True)
    excerpt = _excerpt(messages)
    if not excerpt:
        return replace(head, excluded="no messages"), []
    return replace(head, messages=len(messages), tokens=estimate_tokens_rough(excerpt)), messages


def check_sources(db: Any, refs: list[str], *, profile: Optional[str] = None,
                  current_session_id: Optional[str] = None) -> list[SourceCheck]:
    """Each picked session's preview row (same rules as :func:`build_recovery`)."""
    seen, checks = set(), []
    for ref in refs[:MAX_SESSIONS]:
        check, _ = _check(db, ref, profile=profile, current_session_id=current_session_id)
        if check.session_id and check.session_id in seen:
            continue
        seen.add(check.session_id)
        checks.append(check)
    return checks


def build_recovery(db: Any, refs: list[str], *, profile: Optional[str] = None,
                   current_session_id: Optional[str] = None) -> tuple[list[SourceCheck], list[dict[str, str]], str]:
    """Re-check every picked session NOW and return ``(checks, snapshot, batch)``: ``snapshot`` is the
    review input built only from sessions that still pass (empty when none do); ``batch`` labels the
    staged writes."""
    checks, parts, seen = [], [], set()
    for ref in refs[:MAX_SESSIONS]:
        check, messages = _check(db, ref, profile=profile, current_session_id=current_session_id)
        if check.session_id and check.session_id in seen:
            continue
        seen.add(check.session_id)
        checks.append(check)
        if check.excluded is None:
            when = time.strftime("%Y-%m-%d", time.localtime(check.started_at)) if check.started_at else "?"
            header = json.dumps({"session": check.session_id, "title": check.title, "started": when})
            parts.append(f"=== Session {header} ===\n{_excerpt(messages)}")
    if not parts:
        return checks, [], ""
    batch = f"recovered-{uuid.uuid4().hex[:6]}"
    snapshot = [
        {"role": "user", "content": "Excerpts from earlier sessions, for a lesson review:\n\n" + "\n\n".join(parts)},
        {"role": "assistant", "content": "I have read the excerpts."},
    ]
    return checks, snapshot, batch


def format_preview(checks: list[SourceCheck]) -> list[str]:
    """Plain lines: one per picked session, then the input total."""
    lines, total, used = [], 0, 0
    for c in checks:
        when = time.strftime("%Y-%m-%d", time.localtime(c.started_at)) if c.started_at else ""
        name = c.title or c.session_id or c.ref
        if c.excluded:
            lines.append(f"  ✗ {name} — skipped: {c.excluded}")
        else:
            used += 1
            total += c.tokens
            lines.append(f"  ✓ {name} ({c.session_id}, {when}) — {c.messages} messages, ~{c.tokens:,} tokens")
    lines.append(f"  {used} of {len(checks)} sessions contribute; review input ~{total:,} tokens "
                 f"(each session capped at ~{SESSION_CHAR_BUDGET // 4:,}).")
    return lines
