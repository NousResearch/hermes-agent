"""Serialize kanban cards that declare the same target file.

Two cards in the same board that name the same file must not run at the same
time: both workers edit it, and whichever writes last silently erases the other.
The failure is invisible in the board — both cards report success — and it only
surfaces later as a regression nobody attributes to the dispatch.

The lock is *declared*, never inferred. A card opts in with one line in its body:

    Target-file: src/Instrulab.Core/Pdf.cs

or, for several:

    Target-files: src/A.cs, src/B.cs

Nothing else is scanned. Extracting file-looking words out of prose would lock
cards that merely *mention* a path, and a card that never dispatches is a worse
failure than one that collides, because nobody sees it. A card with no
declaration is never held back.

Matching is exact after normalisation (separators to ``/``, a leading ``./``
dropped, repeated slashes collapsed). Declare the same form across cards —
``Pdf.cs`` and ``src/Core/Pdf.cs`` are two different targets on purpose, so a
bare filename never silently claims every path that ends in it.

Only ``running`` cards block. ``ready``, ``review`` and archived cards do not.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Iterable, Optional

#: Body line that declares the files a card will modify. Accepts the singular and
#: plural spelling in snake_case or kebab-case, case-insensitively, because a
#: human typing a task body will not remember which one the code chose.
_DECLARATION_RE = re.compile(
    r"^[ \t]*target[-_ ]?files?[ \t]*:[ \t]*(?P<paths>.+?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

#: A path we are willing to accept as a declaration. Deliberately permissive
#: about the shape (dotfiles, nested dirs, no extension) and strict about length
#: so a runaway body line cannot become a pathological lock key.
_MAX_PATH_LEN = 400


def normalize_target(path: str) -> Optional[str]:
    """Return the canonical form of one declared path, or None if unusable.

    Normalisation is intentionally minimal and lossless: it removes the three
    differences that are never meaningful (``\\`` vs ``/``, a leading ``./``, and
    doubled ``/``) and refuses to guess at anything else.
    """
    if not isinstance(path, str):
        return None
    cleaned = path.strip().strip("`'\"")
    if not cleaned or len(cleaned) > _MAX_PATH_LEN:
        return None
    cleaned = cleaned.replace("\\", "/")
    cleaned = re.sub(r"/{2,}", "/", cleaned)
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip("/")
    if not cleaned or cleaned in {".", ".."}:
        return None
    return cleaned


def parse_target_files(body: Optional[str]) -> frozenset[str]:
    """Every file a card declares as a target, in normalised form.

    Multiple declaration lines accumulate; a single line may list several paths
    separated by commas. Returns an empty set for a body with no declaration,
    which callers must treat as "no lock" rather than "lock everything".
    """
    if not body:
        return frozenset()
    found: set[str] = set()
    for match in _DECLARATION_RE.finditer(body):
        for part in match.group("paths").split(","):
            normalised = normalize_target(part)
            if normalised:
                found.add(normalised)
    return frozenset(found)


def running_targets(conn: sqlite3.Connection) -> dict[str, frozenset[str]]:
    """Map ``task_id -> declared targets`` for every card currently running.

    Cards with no declaration are omitted: they hold no lock, so carrying them
    would only cost a dict entry and a comparison on every dispatch tick.
    """
    held: dict[str, frozenset[str]] = {}
    for row in conn.execute(
        "SELECT id, body FROM tasks WHERE status = 'running'"
    ):
        targets = parse_target_files(row["body"])
        if targets:
            held[row["id"]] = targets
    return held


def find_conflict(
    task_id: str,
    targets: Iterable[str],
    held: dict[str, frozenset[str]],
) -> Optional[tuple[str, str]]:
    """Return ``(blocking_task_id, shared_path)`` when this card must wait.

    ``held`` comes from :func:`running_targets` and is built once per dispatch
    tick, not per card. The comparison skips the card's own id so a card that is
    somehow both ready and running cannot deadlock against itself.

    Deterministic: when several running cards conflict, the lowest task id wins,
    so the reason a card is held back does not change between ticks for no
    reason.
    """
    wanted = {t for t in targets if t}
    if not wanted:
        return None
    for other_id in sorted(held):
        if other_id == task_id:
            continue
        shared = wanted & held[other_id]
        if shared:
            return other_id, sorted(shared)[0]
    return None


def lock_reason(blocking_task_id: str, shared_path: str) -> str:
    """Operator-facing one-liner naming why a card did not dispatch."""
    return f"target file '{shared_path}' is held by {blocking_task_id}"
