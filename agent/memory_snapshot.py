"""Content-free receipt of the built-in memory a chat's system prompt carries (LIFE-027).

A chat freezes MEMORY.md / USER.md into its system prompt when the prompt is built (session start and
each compression rebuild); later writes reach only new prompts. This compares the blocks found in a
session's persisted prompt with what a new chat in the same profile would load from disk now, as entry
counts, sizes and short fingerprints. It never returns memory text and never touches the running prompt.

A session with no stored prompt (legacy row, or no turn built one yet) is ``unknown``, never "empty".
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Optional

from tools.memory_tool_store import ENTRY_DELIMITER, MEMORY_BLOCK_HEADERS

SCOPES = ("memory", "user")
_SEP = "═" * 46
# ``MemoryStore._render_block``: sep / "<title> [<pct>% — <chars>/<limit> chars]" / sep / body.
_HEADER = re.compile(r"^" + _SEP + r"\n(?P<title>[^\n\[]+?) \[\d+% — (?P<chars>[\d,]+)/[\d,]+ chars\]\n" + _SEP + r"\n",
                     re.MULTILINE)


def _side(body: Optional[str]) -> dict[str, Any]:
    if not body:
        return {"loaded": "none", "entries": 0, "chars": 0, "fingerprint": None}
    return {"loaded": "loaded", "entries": body.count(ENTRY_DELIMITER) + 1, "chars": len(body),
            "fingerprint": "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]}


_UNKNOWN_SIDE = {"loaded": "unknown", "entries": None, "chars": None, "fingerprint": None}


def _block_spans(text: str) -> dict[str, Optional[tuple[int, int, int]]]:
    """``{scope: (header_start, body_start, end)}`` per built-in memory block in *text*; ``None`` when the
    scope's block is ambiguous or incomplete. The header states the body's exact length, so the body is
    sliced by it, not by a guessed boundary."""
    titles = {title: scope for scope, title in MEMORY_BLOCK_HEADERS.items()}
    found: dict[str, Optional[tuple[int, int, int]]] = {}
    end = 0
    for match in _HEADER.finditer(text or ""):
        scope = titles.get(match.group("title"))
        if scope is None or match.start() < end:
            continue  # A header quoted inside a memory entry is not another block.
        raw = match.group("chars")
        digits = raw.replace(",", "")
        size = int(digits) if digits and len(digits) <= len(str(len(text))) else 0
        if not size or raw != f"{size:,}" or match.end() + size > len(text):
            found.setdefault(scope, None)
            continue
        end = match.end() + size
        # A prompt may quote a complete example. Don't attribute it to the chat.
        found[scope] = None if scope in found else (match.start(), match.end(), end)
    return found


def block_bodies(text: str) -> dict[str, Optional[str]]:
    """``{scope: body}`` for each built-in memory block in *text* (a system prompt or a rendered block)."""
    return {scope: None if span is None else text[span[1]:span[2]] for scope, span in _block_spans(text).items()}


def rendered_blocks(text: str) -> dict[str, Optional[str]]:
    """``{scope: header + body}``: each built-in memory block exactly as *text* carries it (what it costs
    in the prompt); ``None`` for an ambiguous or incomplete block, absent when the prompt has none."""
    return {scope: None if span is None else text[span[0]:span[2]] for scope, span in _block_spans(text).items()}


def current_bodies(store: Any) -> dict[str, str]:
    """What a new chat would render now from *store* (a freshly loaded ``MemoryStore``)."""
    out: dict[str, str] = {}
    for scope in SCOPES:
        if not store.target_enabled(scope):
            continue
        body = block_bodies(store.format_for_system_prompt(scope) or "").get(scope)
        if body:
            out[scope] = body
    return out


def compare(system_prompt: Optional[str], current: dict[str, str]) -> dict[str, Any]:
    """The ``session.memory_snapshot`` payload for a stored *system_prompt* vs *current* bodies."""
    known = bool(system_prompt)
    chat = block_bodies(system_prompt) if known else {}
    scopes = []
    for scope in SCOPES:
        now = _side(current.get(scope))
        if not known or (scope in chat and chat[scope] is None):
            scopes.append({"scope": scope, "status": "unknown", "chat": dict(_UNKNOWN_SIDE), "current": now})
            continue
        was = _side(chat.get(scope))
        scopes.append({"scope": scope, "status": "same" if was["fingerprint"] == now["fingerprint"] else "changed",
                       "chat": was, "current": now})
    stale = any(s["status"] == "changed" for s in scopes)
    return {"state": "known" if known else "unknown", "stale": stale, "fresh_chat_recommended": stale,
            "scopes": scopes}


def snapshot_for_prompt(system_prompt: Optional[str]) -> dict[str, Any]:
    """Compare against the active profile's disk state (``load_on_disk_store`` honours its config)."""
    from tools.memory_tool import load_on_disk_store
    return compare(system_prompt, current_bodies(load_on_disk_store()))


_LABELS = {"memory": "Agent notes (MEMORY.md)", "user": "User profile (USER.md)"}


def _describe(side: dict[str, Any]) -> str:
    if side["loaded"] == "unknown":
        return "unknown"
    if side["loaded"] == "none":
        return "not loaded"
    return f"{side['entries']} entries, {side['chars']:,} chars, {side['fingerprint']}"


def render_lines(payload: dict[str, Any], session_id: str) -> list[str]:
    """Terminal text for ``hermes memory snapshot`` (counts and fingerprints only)."""
    lines = [f"Memory snapshot for session {session_id}"]
    if payload["state"] == "unknown":
        lines.append("  This chat has no stored prompt to read (older session, or no turn yet): snapshot unknown.")
    for scope in payload["scopes"]:
        lines.append(f"  {_LABELS[scope['scope']]}: {scope['status']}")
        lines.append(f"    this chat: {_describe(scope['chat'])}")
        lines.append(f"    a new chat now: {_describe(scope['current'])}")
    if payload["fresh_chat_recommended"]:
        lines.append("  Memory changed since this chat loaded it. Start a new chat to use the current version;"
                     " this chat keeps the version it started with.")
    return lines
