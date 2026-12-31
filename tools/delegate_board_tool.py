"""The ``delegate_board`` tool: the shared context board of one ``delegate_task`` batch.

Sibling children of the same delegate_task call only report to the parent (and only
in their final summary). This tool exposes the batch board from
``agent/delegation_board.py`` so a child can post findings, read what its siblings
posted, search the entries and claim a subject before working on it.

The toolset ``delegation_board`` is opt-in (``delegation.shared_board``, default off) and
granted to delegate children only by ``agent/subagents/toolsets.py``; selection also gates
it to a delegated child context, so no wildcard or parent selection exposes it. It is never
a user-switchable toolset. The handler also refuses any session without a batch id minted
at dispatch, so a parent (or any other session that reaches the registry entry directly)
gets a clear tool error.
The board file and its claim register live under the dispatching parent's profile
home, which the batch builder pins on every child (``_delegation_board_home``); a
profile-routed child therefore still shares the one board of its batch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent import delegation_board as board
from tools.registry import registry, tool_error, tool_result

_DEFAULT_LIMIT = 50
_MAX_LIMIT = 200
_MAX_TTL_MINUTES = 24 * 60
_POST_KINDS = ("note", "finding")


def _p(type_: str, description: str, **extra) -> dict:
    return {"type": type_, **extra, "description": description}


DELEGATE_BOARD_SCHEMA: dict[str, Any] = {
    "name": "delegate_board",
    "description": (
        "Shared context board for the sibling children of one delegate_task batch. "
        "Your siblings can read every entry you post here, and you can read theirs: "
        "post findings or notes, list the newest entries, search them, or claim a "
        "subject so two workers do not do the same work. Entries are numbered G<n>; "
        "claims stay active for ttl_minutes (default 30) and report claims other "
        "siblings already hold. Claims are advisory: a claim announces intent and a "
        "conflict is a signal to coordinate with that sibling, not a lock. The parent "
        "session does not see this board."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": _p(
                "string",
                "'post' adds a note or finding; 'list' returns the newest entries; "
                "'search' matches every query term case-insensitively; 'claim' records "
                "a claim on subject and returns claims other siblings hold.",
                enum=["post", "list", "search", "claim"],
            ),
            "text": _p("string", "Entry text for action='post' (capped at 500 characters)."),
            "kind": _p(
                "string",
                "Entry kind for action='post' (default 'note'). Identical (kind, text) "
                "entries are deduplicated per board.",
                enum=list(_POST_KINDS),
            ),
            "query": _p("string", "Whitespace-separated search terms for action='search'."),
            "subject": _p("string", "Subject to claim for action='claim' (capped at 500 characters)."),
            "ttl_minutes": _p(
                "integer",
                "Minutes a claim stays active for action='claim' (default 30, max 1440).",
            ),
            "limit": _p(
                "integer",
                "Maximum entries returned for action='list' or 'search' (default 50, max 200).",
            ),
        },
        "required": ["action"],
    },
}


def _bounded_positive_int(value: Any, name: str, default: int, maximum: int) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"delegate_board {name} must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"delegate_board {name} must be a positive integer") from exc
    if number <= 0:
        raise ValueError(f"delegate_board {name} must be a positive integer")
    return min(number, maximum)


def _batch_id(parent_agent: Any) -> str:
    """The batch id minted at dispatch and stamped on every child of the batch.

    ``_delegation_board_id`` is set by the batch builder independent of optional
    live-transcript recording; ``_delegation_id`` (the live batch id) is accepted
    as the same batch key when present. Nothing is derived from ambient per-child
    identity: without a dispatch-stamped batch id the board is unavailable.
    """
    for attr in ("_delegation_board_id", "_delegation_id"):
        value = str(getattr(parent_agent, attr, "") or "").strip()
        if value:
            return value
    return ""


def _board_home(parent_agent: Any) -> Any:
    """The dispatching parent's profile home pinned on the child, or None for ambient."""
    home = getattr(parent_agent, "_delegation_board_home", None)
    return home if isinstance(home, (str, Path)) else None


def _author(parent_agent: Any) -> str:
    for attr in ("_subagent_id", "session_id"):
        value = str(getattr(parent_agent, attr, "") or "").strip()
        if value:
            return value
    return "child"


def _entry_view(entry: dict[str, Any]) -> dict[str, Any]:
    view: dict[str, Any] = {"id": board.entry_label(entry)}
    for key in ("n", "ts", "author", "kind", "text", "ttl_minutes"):
        if key in entry:
            view[key] = entry[key]
    return view


def _handle_delegate_board(args: dict, parent_agent: Any = None) -> str:
    if parent_agent is None:
        # Production dispatch (tools/calls.py -> registry) forwards only the ids, never the
        # agent: the tool executor binds the child it is dispatching for, and the batch id it
        # was stamped with at build time is the only thing that admits the call.
        parent_agent = board.bound_child()
    batch_id = _batch_id(parent_agent)
    if not batch_id:
        return tool_error(
            "delegate_board is available to delegate_task children only: this session "
            "is not part of a delegation batch."
        )
    action = str(args.get("action") or "").strip().lower()
    author = _author(parent_agent)
    home = _board_home(parent_agent)
    try:
        if action == "post":
            kind = str(args.get("kind") or "note").strip().lower()
            if kind not in _POST_KINDS:
                return tool_error(
                    f"delegate_board kind for action='post' must be one of {_POST_KINDS}; got {kind!r}"
                )
            entry = board.post(
                args.get("text"), batch_id=batch_id, author=author, kind=kind, home=home
            )
            return tool_result(ok=True, entry=_entry_view(entry))
        if action == "list":
            limit = _bounded_positive_int(args.get("limit"), "limit", _DEFAULT_LIMIT, _MAX_LIMIT)
            entries = board.entries(batch_id, limit=limit, home=home)
            return tool_result(
                ok=True, count=len(entries), entries=[_entry_view(entry) for entry in entries]
            )
        if action == "search":
            limit = _bounded_positive_int(args.get("limit"), "limit", _DEFAULT_LIMIT, _MAX_LIMIT)
            entries = board.search(batch_id, args.get("query"), limit=limit, home=home)
            return tool_result(
                ok=True, count=len(entries), entries=[_entry_view(entry) for entry in entries]
            )
        if action == "claim":
            ttl = _bounded_positive_int(
                args.get("ttl_minutes"),
                "ttl_minutes",
                board.DEFAULT_CLAIM_TTL_MINUTES,
                _MAX_TTL_MINUTES,
            )
            entry, conflicts = board.claim(
                batch_id, args.get("subject"), author, ttl_minutes=ttl, home=home
            )
            return tool_result(
                ok=True, entry=_entry_view(entry), conflicts=conflicts, conflict=bool(conflicts)
            )
    except ValueError as exc:
        return tool_error(str(exc))
    return tool_error(
        f"delegate_board action must be one of 'post', 'list', 'search', 'claim'; got {action!r}"
    )


registry.register(
    name="delegate_board",
    toolset="delegation_board",
    schema=DELEGATE_BOARD_SCHEMA,
    handler=_handle_delegate_board,
)
