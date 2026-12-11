"""Exercise the required SQLite features on disposable, in-memory databases."""

import sqlite3
import sys
from contextlib import closing

from hermes_upgrade.preflight.problem import Problem


def _probe(name: str) -> bool:
    try:
        with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
            if name == "json":
                return db.execute("select json_extract(?, ?)", ('{"v":42}', "$.v")).fetchone() == (42,)
            if name in {"fts5", "trigram"}:
                tokenizer = ", tokenize='trigram'" if name == "trigram" else ""
                db.execute(f"CREATE VIRTUAL TABLE probe USING fts5(value{tokenizer})")
                return True
            if name == "writable-schema":
                db.execute("CREATE TABLE probe(original)")
                db.execute("PRAGMA writable_schema=ON")
                db.execute("UPDATE sqlite_master SET sql='CREATE TABLE probe(changed)' WHERE name='probe'")
                db.execute("PRAGMA writable_schema=RESET")
                return (
                    db.execute("PRAGMA writable_schema").fetchone() == (0,)
                    and db.execute("PRAGMA table_info(probe)").fetchone()[1] == "changed"
                )
    except sqlite3.Error:
        return False
    return False


def check(required: frozenset[str]) -> list[Problem]:
    """Return one refusal per unavailable requested feature without opening installation databases."""
    return [
        Problem(
            "sqlite-capability-missing",
            f"Use a Python with SQLite {name} support instead of {sys.executable}.",
            (sys.executable,),
        )
        for name in sorted(required)
        if not _probe(name)
    ]
