"""Canonical logical dump of a quiescent fixture, without opening any release code."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import tarfile
from contextlib import closing
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

# "bytes": every FTS5 shadow row exactly as stored (the canonical, manifest-pinned dump).
# "logical": the <name>_data and <name>_idx shadow rows of each FTS5 table, whose bytes depend
# on the writing SQLite's version, are replaced by what that index means: its postings and the
# outcome of FTS5's own integrity check. Schema text, content, _docsize and _config stay exact.
FTS_MODES = ("bytes", "logical")
_NAME = r"""(?:"(?:[^"]|"")*"|`(?:[^`]|``)*`|'(?:[^']|'')*'|\[[^\]]*\]|[^\s.(]+)"""
_FTS5 = re.compile(
    rf"\s*CREATE\s+VIRTUAL\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:{_NAME}\s*\.\s*)?{_NAME}"
    r"""\s+USING\s+(["`']?)fts5\1\s*(?:\(|$)""",
    re.IGNORECASE | re.DOTALL,
)
_POSTING = ("term", "doc", "col", "offset")
# SQLite folds only ASCII letters when it matches names.
_ASCII_FOLD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def fts_mode(fts: str) -> str:
    if fts not in FTS_MODES:
        raise ValueError(f"unknown FTS comparison mode: {fts!r}")
    return fts


# Adapted from the research builder inside/dump.py:13-74; portable paths and byte serialization.
def encoded(row: sqlite3.Row) -> dict:
    """Preserve SQLite types, including opaque FTS index pages."""
    return {k: ({"blob": v.hex()} if isinstance(v, bytes) else v) for k, v in dict(row).items()}


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _code(error: sqlite3.Error) -> str:
    """Only the result code: FTS5's message wording differs between SQLite releases."""
    return getattr(error, "sqlite_errorname", None) or type(error).__name__


def _fts5_logical(name: str, db: sqlite3.Connection) -> tuple[dict, dict]:
    q = _quoted(name)
    checks = {}
    try:
        db.execute(f"INSERT INTO {q}({q}, rank) VALUES('integrity-check', 1)")
        checks["integrity-check rank=1"] = "ok"
    except sqlite3.Error as e:
        checks["integrity-check rank=1"] = _code(e)
    rows = []
    vocab = "temp.golden_fts5_instances"
    try:
        db.execute(f"CREATE VIRTUAL TABLE {vocab} USING fts5vocab(main, {q}, instance)")
        rows = [dict(zip(_POSTING, r, strict=True)) for r in db.execute(f"SELECT * FROM {vocab}")]
        checks["fts5vocab instance"] = "ok"
    except sqlite3.Error as e:
        rows = []
        checks["fts5vocab instance"] = _code(e)
    finally:
        db.execute(f"DROP TABLE IF EXISTS {vocab}")
    rows.sort(key=lambda r: json.dumps(r, sort_keys=True))
    postings = {
        "logical": "fts5vocab instance",
        "count": len(rows),
        "rows": rows,
        "primary_key": list(_POSTING),
    }
    outcomes = [{"check": k, "result": v} for k, v in sorted(checks.items())]
    return postings, {
        "logical": "fts5 checks",
        "count": len(outcomes),
        "rows": outcomes,
        "primary_key": ["check"],
    }


def _logical_fts(p: Path, master: list[dict], tables: dict) -> None:
    """Replace the version-dependent physical index of every FTS5 table, in place.

    integrity-check needs a writable handle, so both checks run on a private copy: the store
    itself is never opened for writing. rank=1 also checks an external-content index against its
    content. The postings are every token instance (fts5vocab), a function of content, tokenizer
    and options only, never of segment layout or record format.
    """
    keys = {name.translate(_ASCII_FOLD): name for name in tables}
    shadows = {}
    for r in master:
        if r["type"] == "table" and isinstance(r["sql"], str) and _FTS5.match(r["sql"]):
            folded = r["name"].translate(_ASCII_FOLD)
            data, idx = (keys.get(folded + suffix) for suffix in ("_data", "_idx"))
            if data and idx:
                shadows[r["name"]] = (data, idx)
    if not shadows:
        return
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "store"
        shutil.copyfile(p, copy)
        with closing(sqlite3.connect(copy, autocommit=True)) as db:
            for name, (data, idx) in shadows.items():
                tables[data], tables[idx] = _fts5_logical(name, db)


def database(p: Path, *, fts: str = "bytes") -> dict:
    """Reject live WALs rather than ignoring uncheckpointed data."""
    fts_mode(fts)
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
    if fts == "logical":
        _logical_fts(p, master, tables)
    return {"sqlite_master": master, "tables": tables, "pragmas": pragmas}


def compare_modes() -> bool:
    """Win32 stat synthesizes POSIX bits. Never use them as a comparison oracle."""
    return os.name != "nt" and "modes" not in os.environ.get("HERMES_UPGRADE_TEST_DISABLE", "").split(",")


def stage_snapshot(home: Path, tar: bytes, *, fts: str = "bytes") -> dict:
    """Verify extracted data, using tar modes only where the OS cannot reproduce them.

    Stages contain only files and directories. Reject future links on this fallback
    rather than silently accepting a tarfile substitution of a link by a file.
    """
    tree = snapshot(home, fts=fts)
    if not compare_modes():
        with tarfile.open(fileobj=BytesIO(tar), mode="r:") as archive:
            for member in archive:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"unsupported portable stage member: {member.name}")
                path = PurePosixPath(member.name).relative_to("home").as_posix()
                tree[path]["mode"] = oct(member.mode)
    return tree


def snapshot(home: Path, *, fts: str = "bytes") -> dict:
    """Record file and directory modes, symlinks, text, binary hashes and SQL.

    fts="logical" replaces FTS5 index pages by their meaning (see FTS_MODES); never use it for
    the canonical, manifest-pinned snapshot.
    """
    fts_mode(fts)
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
                entry.update(database(p, fts=fts))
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
