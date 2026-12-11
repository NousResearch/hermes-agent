"""Canonical logical dump of a quiescent fixture, without opening any release code."""

import hashlib
import json
import os
import sqlite3
import stat
import tarfile
from contextlib import closing
from io import BytesIO
from pathlib import Path, PurePosixPath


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
            info = db.execute(f"PRAGMA table_info({q})").fetchall()
            pk = [c["name"] for c in sorted(info, key=lambda c: c["pk"]) if c["pk"]]
            # Rows without a declared key need a stable address, not a sort ordinal.
            columns = {c["name"].lower() for c in info}
            alias = next((a for a in ("_rowid_", "rowid", "oid") if a not in columns), None)
            if not pk and alias is None:
                raise ValueError(f"no addressable row identity: {name}")
            prefix = "" if pk else f"{alias} AS {alias}, "
            records = db.execute(f"SELECT {prefix}* FROM {q}")
            pairs = []
            for record in records:
                row = encoded(record)
                pairs.append((row, None if pk else row.pop(alias)))
            pairs.sort(key=lambda pair: (json.dumps(pair[0], sort_keys=True), pair[1]))
            table = {"count": len(pairs), "rows": [r for r, _ in pairs], "primary_key": pk}
            if not pk:
                table["rowids"] = [i for _, i in pairs]
            tables[name] = table
        pragmas = {
            key: db.execute(f"PRAGMA {key}").fetchone()[0]
            for key in ("user_version", "application_id", "page_size", "auto_vacuum", "encoding")
        }
        # An immutable connection reports DELETE even for a WAL-format file.
        with p.open("rb") as stream:
            versions = stream.read(20)[18:20]
        pragmas["journal_mode"] = {b"\x01\x01": "delete", b"\x02\x02": "wal"}.get(versions, versions.hex())
        return {"sqlite_master": master, "tables": tables, "pragmas": pragmas}


def compare_modes() -> bool:
    """Win32 stat synthesizes POSIX bits. Never use them as a comparison oracle."""
    return os.name != "nt" and "modes" not in os.environ.get("HERMES_UPGRADE_TEST_DISABLE", "").split(",")


def stage_snapshot(home: Path, tar: bytes) -> dict:
    """Verify extracted data, using tar modes only where the OS cannot reproduce them.

    Stages contain only files and directories. Reject future links on this fallback
    rather than silently accepting a tarfile substitution of a link by a file.
    """
    tree = snapshot(home)
    if not compare_modes():
        with tarfile.open(fileobj=BytesIO(tar), mode="r:") as archive:
            for member in archive:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"unsupported portable stage member: {member.name}")
                path = PurePosixPath(member.name).relative_to("home").as_posix()
                tree[path]["mode"] = oct(member.mode)
    return tree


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
