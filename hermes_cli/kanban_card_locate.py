"""Global card-id → board resolution (K-A10).

A bare ``t_...`` id with no board argument used to mean "the current board",
so a card living on any other board answered ``no such task`` and every caller
(the CLI, the dashboard, an orchestrator's tools) fell back to a manual
``--board <slug>`` hunt. This module resolves an id across every *active*
board of the kanban home instead:

* exactly one board holds the card → that slug, used as if the caller had
  named it (same resolution the dispatcher uses for ``--board``);
* several boards hold it → an explicit error listing the slugs, and nothing
  is written (no board is picked for the caller);
* no board holds it → a clear error naming the boards that were searched.

The scan is deliberately refused wherever a machine pin or an isolation fence
applies (:func:`board_fallback_allowed`): a dispatched worker's
``HERMES_KANBAN_DB`` pin and a delegated child's fence are the "workers
physically cannot see other boards" isolation, so a cross-board scan must not
outrank them. Reads only — every DB is opened ``mode=ro`` and a board without
a DB is skipped rather than created.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Slugs named in one error before the list is truncated with a count.
_SLUG_MESSAGE_CAP = 12


@dataclass(frozen=True)
class CardLocation:
    """Where a card id lives across the active boards of one kanban home."""

    task_id: str
    found_in: tuple[str, ...]   # active boards whose DB holds the card
    checked: tuple[str, ...]    # active boards actually scanned (DB present)
    unreadable: tuple[str, ...] # boards whose DB exists but could not be read

    @property
    def unique(self) -> Optional[str]:
        """The one slug holding the card, or ``None`` when ambiguous/absent."""
        return self.found_in[0] if len(self.found_in) == 1 else None


def board_fallback_allowed() -> bool:
    """Whether a caller with no board may resolve a card id globally.

    True only for user-facing, unfenced callers. Any machine pin — the
    dispatcher's ``HERMES_KANBAN_DB`` / ``HERMES_KANBAN_BOARD`` injection, a
    scoped ``--board`` context, or the delegated-child / worker fence
    (:func:`kanban_db._explicit_board_intent_pinned`) — keeps the call on its
    own board instead of scanning across the fence.
    """
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        if os.environ.get(var, "").strip():
            return False
    from hermes_cli import kanban_db as kb
    if (kb._CURRENT_BOARD_OVERRIDE.get() or "").strip():
        return False
    try:
        return not kb._explicit_board_intent_pinned()
    except Exception:
        return False  # unevaluable fence: stay on the current board


def _board_db_path(slug: str) -> Path:
    """A board's DB path, built directly so the scan ignores the env pins the
    pins themselves use (``kanban_db_path`` honours ``HERMES_KANBAN_DB``)."""
    from hermes_cli import kanban_db as kb
    if slug == kb.DEFAULT_BOARD:
        return kb.kanban_home() / "kanban.db"
    return kb.board_dir(slug) / "kanban.db"


def _holds_card(db_path: Path, task_id: str) -> Optional[bool]:
    """``True`` / ``False`` for "this DB holds the card", ``None`` when
    unreadable or absent (corrupt file, no schema, no DB yet — all
    non-fatal)."""
    if not db_path.is_file():
        return None
    conn = None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn.execute(
            "SELECT 1 FROM tasks WHERE id = ? LIMIT 1", (task_id,)).fetchone() is not None
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def locate_card(task_id: str) -> CardLocation:
    """Scan every active board for ``task_id`` (read-only, never creates)."""
    from hermes_cli import kanban_db_boards as kbb

    tid = str(task_id).strip()
    found: list[str] = []
    checked: list[str] = []
    unreadable: list[str] = []
    for meta in kbb.list_boards(include_archived=False):
        slug = str(meta.get("slug") or "")
        if not slug:
            continue
        db_path = _board_db_path(slug)
        if not db_path.is_file():
            continue  # metadata but no DB yet: nothing to search, and no error
        holds = _holds_card(db_path, tid)
        if holds is None:
            unreadable.append(slug)
            continue
        checked.append(slug)
        if holds:
            found.append(slug)
    return CardLocation(task_id=tid, found_in=tuple(found),
                        checked=tuple(checked), unreadable=tuple(unreadable))


def _join_slugs(slugs: tuple[str, ...]) -> str:
    shown = ", ".join(slugs[:_SLUG_MESSAGE_CAP])
    rest = len(slugs) - len(slugs[:_SLUG_MESSAGE_CAP])
    return shown + (f" (+{rest} more — `hermes kanban boards list`)" if rest > 0 else "")


def resolve_card_board(task_id: str) -> tuple[Optional[str], Optional[str]]:
    """``(slug, None)`` when exactly one active board holds the card, else
    ``(None, message)`` describing the ambiguity or the absence. Nothing is
    mutated on either error path."""
    location = locate_card(task_id)
    if location.unique:
        return location.unique, None
    if location.found_in:
        return None, (
            f"task {location.task_id} exists on {len(location.found_in)} boards "
            f"({_join_slugs(location.found_in)}); nothing changed. Re-run with an "
            f"explicit board — `--board <slug>` on the CLI, or board=<slug> from "
            f"a tool call."
        )
    searched = _join_slugs(location.checked) or "(none)"
    unreadable = (f" unreadable: {_join_slugs(location.unreadable)}" if location.unreadable else "")
    return None, (
        f"no such task: {location.task_id} on any active board "
        f"(searched: {searched}).{unreadable} Discover ids with "
        f"`hermes kanban boards list` / kanban_list."
    )