"""The body foreign keys of the prefix split: ``prefixes.system_prompt_sha256`` references ``prefix_prompts`` and
``prefixes.tools_sha256`` references ``prefix_tools``.

The engine refuses a prefix naming a body its store does not hold (through the provider's own connection, whose
foreign keys the holder turns on), and admin salvage treats a source prefix naming a missing body as it treats any
row whose parent is missing: the row is copied (foreign keys are off during the copy) and the verification reports
it, so the salvage is not verified.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

import pytest

from persistence.conversation.sessions import NewSession
from persistence import SessionId
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2StoreAdmin, _holders
# The store fixture (a fresh sqlite-v2 store handle).
from tests.persistence_sqlite_v2.test_stmt_budgets import store

PROMPT = "be brief"
TOOLS = json.dumps([{"name": "terminal"}])
_INSERT_PREFIX = ("INSERT INTO prefixes (sha256, system_prompt_sha256, tools_sha256, model, created_at) "
                  "VALUES (?, ?, ?, 'm1', 0)")


def digest(text: Optional[str]) -> Optional[str]:
    return None if text is None else hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


@pytest.fixture(autouse=True)
def _patient_holder_scans(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_holders, "_DARWIN_SCAN_TIMEOUT_S", 60.0)


@pytest.mark.parametrize("missing", ["prompt", "tools"])
def test_the_engine_refuses_a_prefix_naming_a_missing_body(store: Any, missing: str):
    store.sessions.create(NewSession(SessionId("s"), "cli", system_prompt=PROMPT, model="m1"))
    store.sessions.update_tool_pin(SessionId("s"), json.loads(TOOLS))
    prompt = "f" * 64 if missing == "prompt" else digest(PROMPT)
    tools = "f" * 64 if missing == "tools" else digest(TOOLS)
    holder = store.holder()
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        holder.write(lambda conn: conn.execute(_INSERT_PREFIX, ("e" * 64, prompt, tools)))
    assert holder.write(lambda conn: conn.execute("SELECT COUNT(*) FROM prefixes WHERE sha256 = ?",
                                                  ("e" * 64,)).fetchone()) == (0,)
    # The same row naming bodies the store holds (or no body) lands.
    holder.write(lambda conn: conn.execute(_INSERT_PREFIX, ("e" * 64, digest(PROMPT), None)))


def test_the_engine_lets_no_body_row_go_while_a_prefix_names_it(store: Any):
    store.sessions.create(NewSession(SessionId("s"), "cli", system_prompt=PROMPT, model="m1"))
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        store.holder().write(lambda conn: conn.execute("DELETE FROM prefix_prompts"))


def _damaged(directory: Path) -> Path:
    """A store holding one session whose prefix names a prompt body the store lacks. The engine refuses to write
    one, so the damage is planted by a raw connection with foreign keys off (SQLite's default)."""
    directory.mkdir(parents=True, exist_ok=True)
    db = directory / "state.db"
    StoreHolder(db).close()
    now = time.time()
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("BEGIN")
        conn.execute("INSERT OR IGNORE INTO principals (id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.execute("INSERT INTO sessions (id, owner_principal_id, created_via, created_at) VALUES ('s', 'uid:1', "
                     "'cli', ?)", (now,))
        conn.execute("INSERT INTO session_origins (session_id, source, origin_text, updated_at) VALUES ('s', 'cli', "
                     "'{}', ?)", (now,))
        conn.execute("INSERT INTO prefix_tools (sha256, tools_json) VALUES (?, ?)", (digest(TOOLS), TOOLS))
        conn.execute(_INSERT_PREFIX, ("a" * 64, digest(PROMPT), digest(TOOLS)))
        conn.execute("INSERT INTO messages (session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "VALUES ('s', 1, 'prefix', ?, ?, 'prompt')", (now, "a" * 64))
        conn.execute("COMMIT")
    return db


def test_salvage_reports_a_prefix_naming_a_missing_body_as_a_row_with_a_missing_parent(tmp_path: Path):
    db = _damaged(tmp_path / "home")
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    report = V2StoreAdmin(db, read_only=False).recover_transcripts(db, out)
    # The row is kept, as any row whose parent is missing is kept, and nothing is lost by the copy ...
    assert report["copy"]["prefixes"] == {"status": "copied", "copied_rows": 1}
    assert report["complete"] is True
    # ... and the verification names it: the salvage is not verified.
    assert report["verified"] is False
    assert report["verification"]["errors"] == ["1 row(s) reference a missing parent (first in prefixes)"]
    with closing(sqlite3.connect(str(out))) as conn:
        assert [(row[0], row[2]) for row in conn.execute("PRAGMA foreign_key_check(prefixes)")] == [
            ("prefixes", "prefix_prompts")]
