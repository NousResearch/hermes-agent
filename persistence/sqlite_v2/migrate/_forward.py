"""The legacy-to-sqlite-v2 steps of phase P3, in run order: plan in set SQL over ``work.db`` (``_fwd_plan``), write
the entries and their parts set-based (``_fwd_entries``), then the ledgers and store-wide families (``_fwd_ledgers``,
``_fwd_families``). A source holding a family no step carries is refused by ``unsupported_families``.

Every step is one transaction, or chunks committed with their high-water; no step reads the wall clock or draws a
random id, and every write is ordered, so a rerun after a kill writes byte-identical files.
"""

from __future__ import annotations

import sqlite3

from ._fwd_entries import entries_bounds, entries_chunk, step_reactions
from ._fwd_families import UNSUPPORTED_KEY_FAMILIES, step_routes, step_state_meta, step_usage
from ._fwd_ledgers import (
    RESULT_CHUNK, results_bounds, results_chunk, step_delegations, step_ledger_plan, step_turns)
from ._fwd_plan import step_plan, step_prefixes, step_segments, step_sessions
from ._fwd_rows import step_deliveries, step_runs, step_subagents, step_tool_attempts, step_topics
from ._runner import ChunkedStep, Step

__all__ = ["STEPS", "unsupported_families"]

STEPS: list[Step | ChunkedStep] = [
    Step("segments", step_segments),
    Step("sessions", step_sessions),
    Step("plan", step_plan),
    Step("prefixes", step_prefixes),
    ChunkedStep("entries", entries_bounds, entries_chunk),
    Step("reactions", step_reactions),
    Step("tool_attempts", step_tool_attempts),
    Step("usage", step_usage),
    Step("ledger_plan", step_ledger_plan),
    ChunkedStep("admission_results", results_bounds, results_chunk, RESULT_CHUNK),
    Step("turns", step_turns),
    Step("runs", step_runs),
    Step("delegations", step_delegations),
    Step("state_meta", step_state_meta),
    Step("routes", step_routes),
    Step("subagents", step_subagents),
    Step("deliveries", step_deliveries),
    Step("topics", step_topics),
]


# legacy table -> family name, for the tables no step carries: none (the bench fixture's scrub reads this list).
_UNCARRIED_TABLES: dict[str, str] = {}


def unsupported_families(conn: sqlite3.Connection) -> list[str]:
    """The non-empty source families no step carries (``conn`` on the source)."""
    present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    out = []
    for table, family in _UNCARRIED_TABLES.items():
        if table in present and conn.execute(f"SELECT EXISTS(SELECT 1 FROM {table})").fetchone()[0]:
            out.append(family)
    if "state_meta" in present:
        for prefix, family in UNSUPPORTED_KEY_FAMILIES.items():
            if conn.execute("SELECT EXISTS(SELECT 1 FROM state_meta WHERE substr(key, 1, ?) = ?)",
                            (len(prefix), prefix)).fetchone()[0]:
                out.append(family)
    return sorted(set(out))
