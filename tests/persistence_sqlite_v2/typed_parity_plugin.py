"""A pytest plugin that checks the typed columns of ``turns`` and ``receipts`` against their decoded bodies after every
test of the suites it is loaded into (P2 A2): every row of every ``state.db`` under the test's ``tmp_path``.

Load it with ``-p tests.persistence_sqlite_v2.typed_parity_plugin``; ``TYPED_PARITY_OUT`` names the JSON file it
writes the counts and every mismatch to (keys and column values, never a body). ``test_receipts_typed`` runs it over
the suites of the write verbs.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, TURN_TYPED, receipt_typed_text, turn_typed

STATS: dict[str, Any] = {"tests": 0, "files": 0, "turns": 0, "receipts": 0, "mismatches": [], "unfilled": [],
                         "errors": []}


def _record(test: str, table: str, where: Any, stored: list, decoded: tuple) -> None:
    # every typed cell NULL: a row a test seeded by raw SQL without the columns (the provider never writes
    # p_no_automation NULL, and fills every receipt column its body has); anything else is a wrong fill
    kind = "unfilled" if all(cell is None for cell in stored) else "mismatches"
    STATS[kind].append({"test": test, "table": table, "row": where, "stored": stored,
                        "decoded": decoded if isinstance(decoded, str) else list(decoded)})


def _decoded(fill: Any, body: Any) -> Any:
    try:
        return fill(body)
    except (ValueError, TypeError, RecursionError) as exc:      # a body the fill cannot read: a finding, not a pass
        return f"undecodable: {type(exc).__name__}"


def check(path: Path, test: str) -> None:
    """Every turn and receipt of the store at ``path``; a store the plugin cannot inspect is an error, never a pass."""
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        STATS["errors"].append({"test": test, "file": path.name, "error": str(exc)})
        return
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(receipts)")}
        if "r_session_id" not in columns:
            return
        STATS["files"] += 1
        for rowid, payload, *cells in conn.execute(f"SELECT rowid, payload_json, {', '.join(TURN_TYPED)} FROM turns"):
            STATS["turns"] += 1
            if tuple(cells) != (decoded := _decoded(lambda text: turn_typed(json.loads(text)), payload)):
                _record(test, "turns", rowid, cells, decoded)
        for key, body, *cells in conn.execute(f"SELECT key, result_json, {', '.join(RECEIPT_TYPED)} FROM receipts"):
            STATS["receipts"] += 1
            if tuple(cells) != (decoded := _decoded(receipt_typed_text, body)):
                _record(test, "receipts", key, cells, decoded)
    except sqlite3.Error as exc:
        STATS["errors"].append({"test": test, "file": path.name, "error": str(exc)})
    finally:
        conn.close()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: Any):
    yield
    STATS["tests"] += 1
    tmp = item.funcargs.get("tmp_path") if hasattr(item, "funcargs") else None
    if tmp is not None:
        for path in sorted(Path(tmp).rglob("state.db")):
            check(path, item.nodeid)


def pytest_sessionfinish(session: Any) -> None:
    if out := os.environ.get("TYPED_PARITY_OUT"):
        Path(out).write_text(json.dumps(STATS, indent=1, default=str))
