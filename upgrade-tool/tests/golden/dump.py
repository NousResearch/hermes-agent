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
# SQLite's tokenizer (tokenize.c, sqlite3GetToken), as far as a CREATE VIRTUAL TABLE header needs
# it. Trivia: a run of spaces that starts with \t \n \f \r or ' ' (CC_SPACE) and continues with those
# or \v (sqlite3Isspace), so a \v that does not follow one is illegal; no other character is a
# space (U+0085, U+00A0... unlike Python's \s). A UTF-8 BOM at the START of a token (CC_BOM), "--" to
# the end of the line and "/* */" (an unterminated comment runs to the end). Tokens: quoted names,
# bare words and single characters. Every byte >= 0x80 is an identifier character, so U+00A0 or
# U+3000 is a name, and U+FEFF inside a word continues it; a word starts with A-Z, a-z, _ or any
# non-ASCII character other than U+FEFF, and continues with those, digits and $.
_TOKEN = re.compile(
    r"""([ \t\n\f\r][ \t\n\v\f\r]*|\ufeff|--[^\n]*|/\*.*?(?:\*/|\Z))"""
    r"""|("(?:[^"]|"")*"|`(?:[^`]|``)*`|'(?:[^']|'')*'|\[[^\]]*\]"""
    r"""|[A-Za-z_\x80-\ufefe\uff00-\U0010ffff][A-Za-z0-9_$\x80-\U0010ffff]*|.)""",
    re.DOTALL,
)
# FTS5 creates these for every table (fts5_storage.c, fts5_index.c); _content and _docsize depend
# on its options, and a check over an index missing them fails (raises) on its own.
_FTS5_REQUIRED = ("data", "idx", "config")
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


class FtsCheckUnavailable(RuntimeError):
    """An FTS5 check did not run (interrupted, busy, out of memory, missing module...).

    That is no evidence about the index at all, so it is never recorded as a comparable result:
    two equally failed checks must not compare equal.
    """


def _words(sql: str) -> list[str]:
    return [m[2] for m in _TOKEN.finditer(sql) if m[2]]


def _unquoted(word: str) -> str:
    if word[:1] in "\"`'" and len(word) > 1:
        return word[1:-1].replace(word[0] * 2, word[0])
    return word[1:-1] if word[:1] == "[" else word


def virtual_declaration(sql: str) -> tuple[str, str] | None:
    """(table name, module ASCII-folded) of a CREATE VIRTUAL TABLE statement, else None.

    Read with SQLite's own token rules (see _TOKEN): comments may appear between any two tokens,
    names may be quoted.
    """
    words = _words(sql)
    keys = [w.translate(_ASCII_FOLD) for w in words]
    if keys[:3] != ["create", "virtual", "table"]:
        return None
    i = 3
    if keys[i : i + 3] == ["if", "not", "exists"]:
        i += 3
    i += 2 if keys[i + 1 : i + 2] == ["."] else 0  # [schema .] name
    if keys[i + 1 : i + 2] != ["using"] or i + 2 >= len(words):
        return None
    return _unquoted(words[i]), _unquoted(words[i + 2]).translate(_ASCII_FOLD)


def virtual_module(sql: str) -> str | None:
    """The module of a CREATE VIRTUAL TABLE statement (ASCII-folded), else None."""
    declaration = virtual_declaration(sql)
    return declaration and declaration[1]


def _verdict(store: str, name: str, check: str, error: sqlite3.Error) -> str:
    """The result code when SQLite found the index corrupt; raise when the check did not run.

    Corruption is SQLite's verdict on this index, so it is evidence (an index that disagrees with
    its content, unreadable pages). Every other failure says nothing about the index.
    """
    code = _code(error)
    if code.startswith("SQLITE_CORRUPT"):
        return code
    raise FtsCheckUnavailable(
        f"{store}: FTS5 table {name!r}: {check} did not run: {code} ({error})"
    ) from error


def _fts5_logical(store: str, name: str, db: sqlite3.Connection) -> tuple[dict, dict]:
    q = _quoted(name)
    checks = {}
    check = "integrity-check rank=1"
    try:
        db.execute(f"INSERT INTO main.{q}({q}, rank) VALUES('integrity-check', 1)")
        checks[check] = "ok"
    except sqlite3.Error as e:
        checks[check] = _verdict(store, name, check, e)
    vocab = "temp.golden_fts5_instances"
    check = "fts5vocab instance"
    try:
        try:
            db.execute(f"CREATE VIRTUAL TABLE {vocab} USING fts5vocab(main, {q}, instance)")
            rows = [dict(zip(_POSTING, r, strict=True)) for r in db.execute(f"SELECT * FROM {vocab}")]
            checks[check] = "ok"
        except sqlite3.Error as e:
            checks[check] = _verdict(store, name, check, e)
            # Unreadable postings are not "no postings": one row that no readable index can have
            # (an instance always has a document) keeps them from ever matching an empty index.
            rows = [{"term": None, "doc": None, "col": None, "offset": None, "unreadable": checks[check]}]
    except BaseException as pending:
        # The same fault (a still-armed interrupt, say) may stop the cleanup too: its error must
        # not replace the diagnostic of the check. The connection is disposable; closing it
        # drops the temp schema anyway.
        _drop(db, vocab, store, name, pending)
        raise
    _drop(db, vocab, store, name, None)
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


def _drop(db: sqlite3.Connection, vocab: str, store: str, name: str, pending: BaseException | None) -> None:
    try:
        db.execute(f"DROP TABLE IF EXISTS {vocab}")
    except sqlite3.Error as e:
        if pending is None:
            # The next table's probe would meet a stale vocab table: stop here, labelled.
            raise FtsCheckUnavailable(
                f"{store}: FTS5 table {name!r}: dropping {vocab} did not run: {_code(e)} ({e})"
            ) from e
        pending.add_note(f"{store}: dropping {vocab} also failed: {_code(e)} ({e})")


def _fts5_tables(p: Path, db: sqlite3.Connection, master: list[dict]) -> dict[str, tuple[str, str]]:
    """Every FTS5 table of the store, as {table: (its _data, its _idx)}.

    An FTS5 table is one whose declaration names the fts5 module, whatever shadow tables exist. It
    needs SQLite to classify it as virtual and its required shadows (_data, _idx, _config) as
    shadow tables; a missing or misclassified one raises, since its index has no logical evidence.
    Conversely a virtual table whose <name>_data and <name>_idx SQLite calls shadows, but whose
    declaration is not read as fts5, raises too. A name suffix alone never qualifies: ordinary or
    orphaned tables keep their bytes.
    """
    try:
        # The direct PRAGMA form: an unqualified "FROM pragma_table_list" resolves to a main-schema
        # table of that name first, and CREATE TABLE pragma_table_list(...) is valid.
        listed = [(r["name"], r["type"]) for r in db.execute("PRAGMA main.table_list")]
    except sqlite3.Error as e:
        raise FtsCheckUnavailable(f"{p}: table classification did not run: {_code(e)} ({e})") from e
    kinds = {name.translate(_ASCII_FOLD): (name, kind) for name, kind in listed}

    def kind(name: str) -> str | None:
        return kinds.get(name.translate(_ASCII_FOLD), (None, None))[1]

    found = {}
    for r in master:
        if r["type"] != "table" or not isinstance(r["sql"], str):
            continue
        name, module = r["name"], virtual_module(r["sql"])
        required = [f"{name}_{suffix}" for suffix in _FTS5_REQUIRED]
        observed = {n: kind(n) for n in (name, *required)}
        if module == "fts5":
            if list(observed.values()) != ["virtual", *["shadow"] * len(required)]:
                raise FtsCheckUnavailable(
                    f"{p}: FTS5 table {name!r}: SQLite kinds {observed} (expected the table virtual "
                    "and each required shadow table a shadow): a required shadow table is missing "
                    "or not FTS5's, so this index has no logical evidence"
                )
            found[name] = tuple(kinds[n.translate(_ASCII_FOLD)][0] for n in required[:2])
        elif [observed[n] for n in (name, *required[:2])] == ["virtual", "shadow", "shadow"]:
            raise FtsCheckUnavailable(
                f"{p}: table {name!r}: declared module {module!r}, SQLite kinds {observed}: "
                "cannot tell whether this is an FTS5 index"
            )
    return found


def _logical_fts(p: Path, found: dict[str, tuple[str, str]], tables: dict) -> None:
    """Replace the version-dependent physical index of every FTS5 table, in place.

    integrity-check needs a writable handle, so both checks run on a private copy: the store
    itself is never opened for writing. rank=1 also checks an external-content index against its
    content. The postings are every token instance (fts5vocab), a function of content, tokenizer
    and options only, never of segment layout or record format.

    The tables are those _fts5_tables found (and validated) before any row was read.
    """
    if not found:
        return
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "store"
        shutil.copyfile(p, copy)
        with closing(sqlite3.connect(copy, autocommit=True)) as db:
            for name, (data, idx) in found.items():
                tables[data], tables[idx] = _fts5_logical(str(p), name, db)


def _table(db: sqlite3.Connection, name: str) -> dict:
    q = _quoted(name)
    info = db.execute(f"PRAGMA main.table_info({q})").fetchall()
    pk = [c["name"] for c in sorted(info, key=lambda c: c["pk"]) if c["pk"]]
    # Rows without a declared key need a stable address, not a sort ordinal.
    columns = {c["name"].lower() for c in info}
    alias = next((a for a in ("_rowid_", "rowid", "oid") if a not in columns), None)
    if not pk and alias is None:
        raise ValueError(f"no addressable row identity: {name}")
    prefix = "" if pk else f"{alias} AS {alias}, "
    records = db.execute(f"SELECT {prefix}* FROM main.{q}")
    pairs = []
    for record in records:
        row = encoded(record)
        pairs.append((row, None if pk else row.pop(alias)))
    pairs.sort(key=lambda pair: (json.dumps(pair[0], sort_keys=True), pair[1]))
    table = {"count": len(pairs), "rows": [r for r, _ in pairs], "primary_key": pk}
    if not pk:
        table["rowids"] = [i for _, i in pairs]
    return table


def database(p: Path, *, fts: str = "bytes") -> dict:
    """Reject live WALs rather than ignoring uncheckpointed data."""
    fts_mode(fts)
    wal = Path(str(p) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"live WAL: {p}")
    with closing(sqlite3.connect(p.absolute().as_uri() + "?immutable=1&mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        master = [encoded(r) for r in db.execute("select * from main.sqlite_master order by type,name")]
        found = _fts5_tables(p, db, master) if fts == "logical" else {}
        tables = {}
        for r in master:
            if r["type"] != "table":
                continue
            name = r["name"]
            try:
                tables[name] = _table(db, name)
            except sqlite3.Error as e:
                if name not in found:
                    raise
                # Reading an FTS5 table runs its module over the index: no logical evidence.
                raise FtsCheckUnavailable(
                    f"{p}: FTS5 table {name!r}: reading its rows did not run: {_code(e)} ({e})"
                ) from e
        pragmas = {
            key: db.execute(f"PRAGMA main.{key}").fetchone()[0]
            for key in ("user_version", "application_id", "page_size", "auto_vacuum", "encoding")
        }
        # An immutable connection reports DELETE even for a WAL-format file.
        with p.open("rb") as stream:
            versions = stream.read(20)[18:20]
        pragmas["journal_mode"] = {b"\x01\x01": "delete", b"\x02\x02": "wal"}.get(versions, versions.hex())
    _logical_fts(p, found, tables)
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
