"""Canonical logical dump of a quiescent fixture, without opening any release code."""

import hashlib
import json
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path


# Adapted from the research builder inside/dump.py:13-74; portable paths and byte serialization.
def encoded(row: sqlite3.Row) -> dict:
    """Preserve SQLite types, including opaque FTS index pages."""
    return {k: ({"blob": v.hex()} if isinstance(v, bytes) else v) for k, v in dict(row).items()}


def database(p: Path) -> dict:
    """Reject live WALs rather than ignoring uncheckpointed data."""
    wal = Path(str(p) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"live WAL: {p}")
    with closing(sqlite3.connect(p.absolute().as_uri() + "?immutable=1&mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        master = [encoded(r) for r in db.execute("select * from sqlite_master order by type,name")]
        tables = {}
        for r in master:
            if r["type"] != "table":
                continue
            name = r["name"]
            q = '"' + name.replace('"', '""') + '"'
            rows = sorted(
                (encoded(row) for row in db.execute("select * from " + q)),
                key=lambda x: json.dumps(x, sort_keys=True),
            )
            tables[name] = {"count": len(rows), "rows": rows}
        return {"sqlite_master": master, "tables": tables}


def snapshot(home: Path) -> dict:
    """Record file and directory modes, symlinks, text, binary hashes and SQL."""
    result = {}
    for p in (home, *sorted(home.rglob("*"))):
        entry: dict = {"mode": oct(stat.S_IMODE(p.lstat().st_mode))}
        result[p.relative_to(home).as_posix()] = entry
        if p.is_symlink():
            entry["link"] = os.readlink(p)  # noqa: PTH115 - Path would normalize the target spelling.
        elif p.is_dir():
            entry["dir"] = True
        elif p.is_file():
            data = p.read_bytes()
            if data.startswith(b"SQLite format 3\0"):
                entry.update(database(p))
            else:
                try:
                    entry["text"] = data.decode()
                except UnicodeDecodeError:
                    entry["sha256"] = hashlib.sha256(data).hexdigest()
        else:
            raise ValueError(f"unsupported file type: {p}")
    return result


def canonical(tree: dict) -> bytes:
    """Use the builder's exact snapshot.json encoding (including final LF)."""
    return (json.dumps(tree, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
