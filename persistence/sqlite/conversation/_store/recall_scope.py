"""Project-only recall as a SQL predicate over ``sessions s`` (``persistence.conversation.search.ProjectRecallScope``).

Applied inside every search route's WHERE, so LIMIT is never filled by rows across the boundary.
"""

from __future__ import annotations

from persistence.conversation.search import ProjectRecallScope

# A row started before the opt-in, or carried forward from a parent chain that did (compression continuation,
# /branch), is outside: its side is its conversation's earliest start (``agent/project_recall.recall_membership``).
_STARTED_BEFORE = """EXISTS (
    WITH RECURSIVE chain(parent_id, started, depth) AS (
        SELECT s.parent_session_id, s.started_at, 0
        UNION ALL
        SELECT p.parent_session_id, p.started_at, chain.depth + 1
        FROM sessions p JOIN chain ON p.id = chain.parent_id WHERE chain.depth < 16)
    SELECT 1 FROM chain WHERE started IS NULL OR started < ?)"""


def project_scope_clause(where: list[str], params: list, scope: ProjectRecallScope) -> None:
    """Append ``scope.permits`` for the row's session ``s`` to ``where`` / ``params``."""
    if scope.inside is not None:
        where.append(f"(s.project_id = ? AND NOT {_STARTED_BEFORE})")
        params.extend((scope.inside, scope.protected[scope.inside]))
        return
    for project_id, since in scope.protected.items():
        where.append(f"(s.project_id IS NULL OR s.project_id <> ? OR {_STARTED_BEFORE})")
        params.extend((project_id, since))
