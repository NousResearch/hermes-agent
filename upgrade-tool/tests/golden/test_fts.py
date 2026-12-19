"""FTS5 index pages are compared by meaning only when a caller asks for it."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import dump
import harness
import pytest
from changes import Owned, changes
from dump import (
    _FTS5_REQUIRED,
    FtsCheckUnavailable,
    compare_modes,
    snapshot,
    virtual_declaration,
    virtual_module,
)
from harness import (
    assert_matches,
    assert_owned_matches,
    assert_rest_untouched,
    compare,
    differences,
    expected,
    stage,
)

# Lineage 0.21.0 carries the largest seeded FTS content in the published stages.
LINEAGE, RELEASE = "0.21.0", "1.0.2"
INDEXES = ("messages_fts", "messages_fts_trigram")


def _connect(path: Path) -> closing:
    return closing(sqlite3.connect(path, autocommit=True))


def _relayout(store: Path, index: str) -> None:
    """Rewrite one indexed document as SQLite would after another history: same meaning,
    different segments and structure record, as when another SQLite version wrote the pages."""
    with _connect(store) as db:
        row = db.execute(f"SELECT rowid, * FROM {index} ORDER BY rowid LIMIT 1").fetchone()
        names = [c[1] for c in db.execute(f"PRAGMA table_info({index})")]
        columns = ", ".join(names)
        marks = ", ".join("?" * len(row))
        db.execute(f"INSERT INTO {index}({index}, rowid, {columns}) VALUES('delete', {marks})", row)
        db.execute(f"INSERT INTO {index}(rowid, {columns}) VALUES({marks})", row)


def _pages(home: Path, index: str) -> dict:
    return snapshot(home)["state.db"]["tables"][index + "_data"]


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return stage(LINEAGE, RELEASE, tmp_path / "stage")


def test_other_page_bytes_same_meaning(home: Path) -> None:
    before = {index: _pages(home, index) for index in INDEXES}
    for index in INDEXES:
        _relayout(home / "state.db", index)
        assert _pages(home, index) != before[index]
    # Byte comparison stays the default and still sees the rewritten pages...
    diff = compare(home, LINEAGE, RELEASE, data=["state.db"])
    assert any("messages_fts_data" in line for line in diff)
    assert any("messages_fts_trigram_data" in line for line in diff)
    # ...while the logical view finds the same postings and a sound index on both sides.
    assert_matches(home, LINEAGE, RELEASE, data=["**"], fts="logical")
    assert not differences(home, LINEAGE, RELEASE, data=["**"], fts="logical")
    assert_owned_matches(home, LINEAGE, RELEASE, owned=[Owned("state.db")], fts="logical")
    tables = snapshot(home, fts="logical")["state.db"]["tables"]
    for index in INDEXES:
        assert tables[index + "_data"]["count"] > 0
        assert {r["result"] for r in tables[index + "_idx"]["rows"]} == {"ok"}


def test_empty_index_structure_record(tmp_path: Path) -> None:
    """The Termux case: an empty index whose structure/averages records differ in bytes only."""
    homes = []
    for name, history in (
        ("fresh", ""),
        ("rebuilt", "INSERT INTO f(f) VALUES('rebuild');"),
        (
            "emptied",
            "INSERT INTO m VALUES(1, 'hello'); INSERT INTO f(rowid, body) VALUES(1, 'hello');"
            "INSERT INTO f(f, rowid, body) VALUES('delete', 1, 'hello'); DELETE FROM m;",
        ),
    ):
        home = tmp_path / name
        home.mkdir()
        with _connect(home / "store.db") as db:
            db.executescript(
                "CREATE TABLE m(id INTEGER PRIMARY KEY, body TEXT);"
                "CREATE VIRTUAL TABLE f USING fts5(body, content='m', content_rowid='id');" + history
            )
        homes.append(home)
    pages = [snapshot(h)["store.db"]["tables"]["f_data"] for h in homes]
    assert pages[0] != pages[1] and pages[0] != pages[2]
    logical = [snapshot(h, fts="logical")["store.db"] for h in homes]
    assert logical[0] == logical[1] == logical[2]
    assert logical[0]["tables"]["f_data"]["rows"] == []


def test_index_without_document(home: Path) -> None:
    store = home / "state.db"
    with _connect(store) as db:
        row = db.execute("SELECT rowid, content, tool_name, tool_calls FROM messages_fts LIMIT 1").fetchone()
        db.execute(
            "INSERT INTO messages_fts(messages_fts, rowid, content, tool_name, tool_calls)"
            " VALUES('delete', ?, ?, ?, ?)",
            row,
        )
    found = differences(home, LINEAGE, RELEASE, data=["state.db"], fts="logical")
    postings = [d for d in found if d.table == "messages_fts_data"]
    assert postings and {d.kind for d in postings} == {"row_missing"}
    assert {d.key["doc"] for d in postings} == {row[0]}
    checks = [d for d in found if d.table == "messages_fts_idx"]
    assert [(d.kind, d.key, d.columns["result"][1]) for d in checks] == [
        ("row_differs", {"check": "integrity-check rank=1"}, "ok")
    ]
    assert checks[0].columns["result"][0] != "ok"
    # The document's size row goes with it; the other index and all other tables are unaffected.
    assert {d.table for d in found} == {"messages_fts_data", "messages_fts_idx", "messages_fts_docsize"}


def test_corrupt_pages(home: Path) -> None:
    with _connect(home / "state.db") as db:
        db.execute("UPDATE messages_fts_trigram_data SET block = zeroblob(length(block)) WHERE id > 10")
    found = differences(home, LINEAGE, RELEASE, data=["state.db"], fts="logical")
    checks = {d.key["check"]: d.columns["result"] for d in found if d.table == "messages_fts_trigram_idx"}
    assert checks["integrity-check rank=1"][1] == "ok"
    assert checks["integrity-check rank=1"][0].startswith("SQLITE_CORRUPT")


def test_ownership_by_shadow_name(home: Path) -> None:
    with _connect(home / "state.db") as db:
        db.execute("INSERT INTO messages_fts(messages_fts) VALUES('delete-all')")
    owned = [Owned("state.db", tables=["messages_fts_data", "messages_fts_idx"])]
    with pytest.raises(AssertionError, match="messages_fts_data"):
        assert_owned_matches(home, LINEAGE, RELEASE, owned=owned, fts="logical")
    # The same postings and checks are not owned by a grant of other tables.
    assert_owned_matches(
        home, LINEAGE, RELEASE, owned=[Owned("state.db", tables=["messages"])], fts="logical"
    )


@pytest.mark.skipif(not compare_modes() or os.geteuid() == 0, reason="needs enforced POSIX modes")
def test_unwritable_home_is_not_written(home: Path) -> None:
    """The checks work on a home this process cannot write to, and leave it as it was."""
    files = sorted(p for p in home.iterdir() if p.is_file())
    before = [(p.name, p.read_bytes(), p.stat().st_mtime_ns) for p in files]
    (home / "state.db").chmod(0o444)
    home.chmod(0o555)
    try:
        tables = snapshot(home, fts="logical")["state.db"]["tables"]
    finally:
        home.chmod(0o755)
    assert {r["result"] for r in tables["messages_fts_idx"]["rows"]} == {"ok"}
    assert (
        sorted((p.name, p.read_bytes(), p.stat().st_mtime_ns) for p in home.iterdir() if p.is_file())
        == before
    )


def test_modes_cached_separately() -> None:
    canonical = expected(LINEAGE, RELEASE)["state.db"]["tables"]["messages_fts_data"]
    assert all("blob" in r["block"] for r in canonical["rows"])
    logical = expected(LINEAGE, RELEASE, fts="logical")["state.db"]["tables"]["messages_fts_data"]
    assert logical["primary_key"] == ["term", "doc", "col", "offset"]
    assert logical != canonical
    assert expected(LINEAGE, RELEASE)["state.db"]["tables"]["messages_fts_data"] == canonical


def test_only_real_fts5_shadows(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    odd = '"odd ""name"" USING fts4("'
    with _connect(home / "store.db") as db:
        db.executescript(
            f"CREATE VIRTUAL TABLE {odd} USING fts5(body);"
            f"INSERT INTO {odd}(body) VALUES('alpha beta');"
            "CREATE TABLE plain_data(id INTEGER PRIMARY KEY, block BLOB);"
            "CREATE TABLE plain_idx(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID;"
            "INSERT INTO plain_data VALUES(10, x'00');"
        )
    raw = snapshot(home)["store.db"]["tables"]
    tables = snapshot(home, fts="logical")["store.db"]["tables"]
    assert tables["plain_data"] == raw["plain_data"] and tables["plain_idx"] == raw["plain_idx"]
    name = 'odd "name" USING fts4('
    assert [r["term"] for r in tables[name + "_data"]["rows"]] == ["alpha", "beta"]
    assert tables[name + "_docsize"] == raw[name + "_docsize"]
    assert tables[name + "_config"] == raw[name + "_config"]


def test_unknown_mode(home: Path) -> None:
    with pytest.raises(ValueError, match="unknown FTS comparison mode"):
        snapshot(home, fts="semantic")
    with pytest.raises(ValueError, match="unknown FTS comparison mode"):
        compare(home, LINEAGE, RELEASE, data=["state.db"], fts="")


def test_unowned_index_stays_byte_exact(home: Path) -> None:
    """assert_rest_untouched has no logical mode: a relaid-out index it does not own fails it."""
    _relayout(home / "state.db", "messages_fts")
    with pytest.raises(AssertionError, match="messages_fts_data"):
        assert_rest_untouched(home, LINEAGE, RELEASE, owned=[Owned("state.db", tables=["messages"])])


def _wrong_word(store: Path) -> None:
    """Index one document with another word than its content: only rank=1 and the postings see it."""
    with _connect(store) as db:
        row = db.execute(
            "SELECT id, content, tool_name, tool_calls FROM messages_fts_src"
            " WHERE content IS NOT NULL AND trim(content) <> '' ORDER BY id LIMIT 1"
        ).fetchone()
        db.execute(
            "INSERT INTO messages_fts(messages_fts, rowid, content, tool_name, tool_calls)"
            " VALUES('delete', ?, ?, ?, ?)",
            row,
        )
        changed = (row[0], row[1].replace(row[1].split()[0], "wrongword", 1), *row[2:])
        db.execute(
            "INSERT INTO messages_fts(rowid, content, tool_name, tool_calls) VALUES(?, ?, ?, ?)", changed
        )


class _Interrupted:
    """A connection whose matching statements SQLite interrupts (SQLITE_INTERRUPT), others run.

    sticky: once armed, the interrupt stays armed for every later statement (the cleanup too).
    """

    def __init__(self, db: sqlite3.Connection, marker: str, sticky: bool) -> None:
        vars(self).update(db=db, marker=marker, sticky=sticky)

    def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
        if self.marker in sql:
            self.db.set_progress_handler(lambda: 1, 1)
        elif not self.sticky:
            self.db.set_progress_handler(None, 0)
        return self.db.execute(sql, *args)

    def __getattr__(self, name: str) -> object:
        return getattr(self.db, name)

    def __setattr__(self, name: str, value: object) -> None:  # row_factory
        setattr(self.db, name, value)


VOCAB_INTERRUPTED = r"FTS5 table 'messages_fts': fts5vocab instance did not run: SQLITE_INTERRUPT"


@pytest.mark.parametrize(
    ("marker", "sticky", "error"),
    [
        (
            "integrity-check",
            False,
            r"FTS5 table 'messages_fts': integrity-check rank=1 did not run: SQLITE_INTERRUPT",
        ),
        ("fts5vocab(", False, VOCAB_INTERRUPTED),
        ("PRAGMA main.table_list", False, r"table classification did not run: SQLITE_INTERRUPT"),
        # GFTS-01 (second round): the interrupt also stops the cleanup DROP; its error must not
        # replace the check's diagnostic.
        ("fts5vocab(", True, VOCAB_INTERRUPTED),
        ("SELECT * FROM temp.golden_fts5_instances", True, VOCAB_INTERRUPTED),
    ],
)
def test_equal_failures_are_not_equal_evidence(
    home: Path, monkeypatch: pytest.MonkeyPatch, marker: str, sticky: bool, error: str
) -> None:
    """GFTS-01: a wrong index and the golden one meeting the same operational error do not pass."""
    _wrong_word(home / "state.db")
    owned = [Owned("state.db", tables=["messages_fts_data", "messages_fts_idx", "messages_fts_docsize"])]
    with pytest.raises(AssertionError, match="messages_fts_"):
        assert_owned_matches(home, LINEAGE, RELEASE, owned=owned, fts="logical")
    store = (home / "state.db").read_bytes()
    connect = sqlite3.connect

    def interrupted(*args: object, **kwargs: object) -> object:
        # Both the immutable read (classification) and the private writable copy (checks).
        return _Interrupted(connect(*args, **kwargs), marker, sticky)

    expected.cache_clear()
    try:
        with monkeypatch.context() as patched:
            patched.setattr(dump.sqlite3, "connect", interrupted)
            for call in (
                lambda: differences(home, LINEAGE, RELEASE, data=["state.db"], fts="logical"),
                lambda: assert_owned_matches(home, LINEAGE, RELEASE, owned=owned, fts="logical"),
                lambda: snapshot(home, fts="logical"),
            ):
                with pytest.raises(FtsCheckUnavailable, match=error) as raised:
                    call()
                if sticky:  # the cleanup was interrupted too, and said so
                    chain, error_ = [], raised.value
                    while error_ is not None:
                        chain += getattr(error_, "__notes__", [])
                        error_ = error_.__cause__
                    assert any("also failed: SQLITE_INTERRUPT" in note for note in chain), chain
        # Nothing of the failed reference was cached: with the fault gone it is the healthy one.
        reference = expected(LINEAGE, RELEASE, fts="logical")["state.db"]["tables"]
        assert {r["result"] for r in reference["messages_fts_idx"]["rows"]} == {"ok"}
    finally:
        expected.cache_clear()
    assert (home / "state.db").read_bytes() == store
    with pytest.raises(AssertionError, match="messages_fts_"):
        assert_owned_matches(home, LINEAGE, RELEASE, owned=owned, fts="logical")


def _empty_index(store: Path, ddl: str, history: str = "") -> None:
    with _connect(store) as db:
        db.executescript("CREATE TABLE m(id INTEGER PRIMARY KEY, body TEXT);" + ddl + ";" + history)


class _CorruptPostings:
    """A connection on which reading the fts5vocab postings fails as SQLite does on corrupt pages.

    Whether given corrupt bytes make fts5vocab fail or read as fewer postings depends on the
    SQLite version, so the failure itself is injected here; the real corruption is tested below.
    """

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
        if sql.startswith("SELECT * FROM temp.golden_fts5_instances"):
            error = sqlite3.DatabaseError("fts5: corruption found")
            error.sqlite_errorname = "SQLITE_CORRUPT_VTAB"
            raise error
        return self.db.execute(sql, *args)

    def close(self) -> None:
        self.db.close()


def test_unreadable_postings_are_not_empty_postings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Postings SQLite rejects as corrupt never compare equal to an empty index's postings."""
    store = tmp_path / "store.db"
    _empty_index(store, "CREATE VIRTUAL TABLE f USING fts5(body)")
    healthy = dump.database(store, fts="logical")
    assert healthy["tables"]["f_data"]["rows"] == []
    connect = sqlite3.connect
    with monkeypatch.context() as patched:
        patched.setattr(
            dump.sqlite3,
            "connect",
            lambda *a, **k: _CorruptPostings(connect(*a, **k)) if k.get("autocommit") else connect(*a, **k),
        )
        unreadable = dump.database(store, fts="logical")
    assert unreadable["tables"]["f_data"]["rows"] == [
        {"term": None, "doc": None, "col": None, "offset": None, "unreadable": "SQLITE_CORRUPT_VTAB"}
    ]
    assert {d.table for d in changes("store.db", unreadable, healthy, "")} == {"f_data", "f_idx"}
    # As a golden reference, an unreadable index is refused rather than compared or cached.
    with pytest.raises(FtsCheckUnavailable, match="postings unreadable"):
        harness._readable_reference({"store.db": unreadable}, "golden x/y")


def test_corrupt_segments_differ_from_empty_index(tmp_path: Path) -> None:
    """Real corrupt pages: however this SQLite reads their postings, rank=1 rejects them."""
    healthy, corrupt = tmp_path / "healthy.db", tmp_path / "corrupt.db"
    ddl = "CREATE VIRTUAL TABLE f USING fts5(body)"
    _empty_index(healthy, ddl)
    _empty_index(corrupt, ddl, "INSERT INTO f(body) VALUES('alpha beta');")
    with _connect(corrupt) as db:
        db.execute("UPDATE f_data SET block = zeroblob(length(block)) WHERE id > 10")
    left, right = (dump.database(p, fts="logical") for p in (corrupt, healthy))
    checks = {r["check"]: r["result"] for r in left["tables"]["f_idx"]["rows"]}
    assert checks["integrity-check rank=1"].startswith("SQLITE_CORRUPT")
    assert "f_idx" in {d.table for d in changes("store.db", left, right, "")}


@pytest.mark.parametrize(
    "ddl",
    [
        "CREATE VIRTUAL TABLE f /* metadata */ USING fts5(body)",
        "CREATE VIRTUAL TABLE f USING /* a */ fts5(body)",
        "CREATE VIRTUAL TABLE f -- note\n USING fts5(body)",
        "CREATE\tVIRTUAL\nTABLE main.f USING FTS5 (body)",
        'CREATE VIRTUAL TABLE "f" USING "fts5"(body)',
        "CREATE VIRTUAL TABLE [f] USING [fts5](body)",
        "create virtual table if not exists f using fts5(body)",
    ],
)
def test_any_valid_fts5_declaration(tmp_path: Path, ddl: str) -> None:
    """GFTS-02: an FTS5 table is recognised whatever comments, quoting or spacing its DDL has."""
    stores = [tmp_path / "fresh.db", tmp_path / "rebuilt.db"]
    _empty_index(stores[0], ddl)
    _empty_index(stores[1], ddl, "INSERT INTO f(f) VALUES('rebuild');")
    raw = [dump.database(p)["tables"]["f_data"] for p in stores]
    assert raw[0] != raw[1]
    left, right = (dump.database(p, fts="logical") for p in stores)
    assert left["tables"]["f_data"]["primary_key"] == ["term", "doc", "col", "offset"]
    assert not list(changes("store.db", left, right, ""))


def test_virtual_module() -> None:
    assert virtual_module("CREATE VIRTUAL TABLE x USING fts5vocab(main, f, row)") == "fts5vocab"
    assert virtual_module("CREATE VIRTUAL TABLE 'fts5' USING rtree(id, a, b)") == "rtree"
    assert virtual_module("CREATE VIRTUAL TABLE s.x /* USING fts5 */ USING fts4(a)") == "fts4"
    assert virtual_module('CREATE TABLE "x USING fts5"(a)') is None
    assert virtual_module("CREATE VIRTUAL TABLE x") is None


def test_ordinary_tables_by_suffix_keep_bytes(tmp_path: Path) -> None:
    """A real table with _data/_idx siblings is not an index: its rows stay exact."""
    home = tmp_path / "home"
    home.mkdir()
    with _connect(home / "store.db") as db:
        db.executescript(
            "CREATE TABLE plain(id INTEGER PRIMARY KEY, note TEXT);"
            "CREATE TABLE plain_data(id INTEGER PRIMARY KEY, block BLOB);"
            "CREATE TABLE plain_idx(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID;"
            "INSERT INTO plain_data VALUES(10, x'00');"
        )
    assert snapshot(home, fts="logical") == snapshot(home)


def test_unrecognised_declaration_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When SQLite calls them FTS5 shadows but the declaration is not read as fts5, refuse."""
    store = tmp_path / "store.db"
    _empty_index(store, "CREATE VIRTUAL TABLE f USING fts5(body)")
    monkeypatch.setattr(dump, "virtual_module", lambda sql: None)
    with pytest.raises(FtsCheckUnavailable, match="cannot tell whether this is an FTS5 index"):
        dump.database(store, fts="logical")


def test_cleanup_failure_alone_is_labelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that ran, then a cleanup that did not: labelled, never a stale vocab table later."""
    store = tmp_path / "store.db"
    _empty_index(store, "CREATE VIRTUAL TABLE f USING fts5(body)")
    connect = sqlite3.connect
    with monkeypatch.context() as patched:
        patched.setattr(
            dump.sqlite3, "connect", lambda *a, **k: _Interrupted(connect(*a, **k), "DROP TABLE", False)
        )
        with pytest.raises(
            FtsCheckUnavailable, match=r"'f': dropping temp.golden_fts5_instances did not run"
        ):
            dump.database(store, fts="logical")


# Python's \s plus the BOM: every character SQLite or Python might call a space.
SEPARATORS = [
    *" \t\n\x0b\x0c\r\x1c\x1d\x1e\x1f\x85\xa0\u1680\u2000\u200b\u2028\u2029\u202f\u3000\ufeff",
    "\uf000",
    "\ufffe",
]


def _sqlite_creates(ddl: str) -> str | None:
    """The FTS5 table real SQLite creates from ddl (None if it rejects it).

    When it accepts, the declaration it stored must read as that name and module fts5.
    """
    with closing(sqlite3.connect(":memory:")) as db:
        try:
            db.execute(ddl)
        except sqlite3.Error:
            return None
        (name, stored), *more = db.execute(
            "SELECT name, sql FROM sqlite_master WHERE sql LIKE 'CREATE VIRTUAL%'"
        )
        kinds = {name: kind for _, name, kind, *_ in db.execute("PRAGMA main.table_list")}
        assert not more and kinds[name] == "virtual" and kinds[name + "_data"] == "shadow", ascii(ddl)
        assert virtual_declaration(stored) == (name, "fts5"), ascii(stored)
        return name


@pytest.mark.parametrize("c", SEPARATORS, ids=lambda c: f"U+{ord(c):04X}")
def test_declaration_tokens_follow_sqlite(c: str) -> None:
    """GFTS-02: whitespace, identifier and BOM rules are SQLite's, checked against real SQLite.

    Every declaration SQLite accepts must read as the name it created and module fts5. The table
    of what SQLite creates is pinned from tokenize.c, so a different SQLite rule shows up here: a
    run of spaces starts with TAB, LF, FF, CR or ' ' and may go on with VT; any other character
    >= U+0080 is part of a name, except U+FEFF at the start of a token, which is trivia; other
    ASCII controls are illegal.
    """
    space, bom, word = c in " \t\n\x0c\r", c == "\ufeff", c >= "\x80"
    start = word and not bom  # may start a name
    more = space or c == "\x0b"  # may continue a run of spaces
    cases = {
        f"CREATE VIRTUAL TABLE{c}f USING fts5(body)": "f" if space else None,
        f"CREATE VIRTUAL TABLE {c} USING fts5(body)": c if start else None,
        f"CREATE VIRTUAL TABLE {c}f USING fts5(body)": c + "f" if start else "f" if more or bom else None,
        f"CREATE VIRTUAL TABLE f{c} USING fts5(body)": "f" + c if word else "f" if space else None,
        f"CREATE VIRTUAL TABLE f USING{c}fts5(body)": "f" if space else None,
        f"CREATE VIRTUAL TABLE f USING {c}fts5(body)": "f" if more or bom else None,
        f"CREATE VIRTUAL TABLE f{c}USING fts5(body)": "f" if space else None,
    }
    assert {ddl: _sqlite_creates(ddl) for ddl in cases} == cases


@pytest.mark.parametrize(
    ("name", "ddl"),
    [
        ("\xa0", "CREATE VIRTUAL TABLE \xa0 USING fts5(body)"),
        ("\u3000f", "CREATE VIRTUAL TABLE \u3000f USING fts5(body)"),
        ("f", "CREATE VIRTUAL TABLE f USING \ufefffts5(body)"),
        ("f", "CREATE VIRTUAL TABLE \ufefff\x0cUSING\r\x0bfts5(body)"),
    ],
    ids=["nbsp-name", "ideographic-space-name", "bom-before-module", "bom-ff-cr-vt"],
)
def test_sqlite_trivia_and_identifiers(tmp_path: Path, name: str, ddl: str) -> None:
    """GFTS-02: equal DDL, different layout: logically equal, physically different."""
    q = '"' + name + '"'
    stores = [tmp_path / "fresh.db", tmp_path / "rebuilt.db"]
    insert = f"INSERT INTO {q}(rowid, body) VALUES(1, 'alpha beta');"
    _empty_index(stores[0], ddl, insert)
    _empty_index(stores[1], ddl, f"{insert} DELETE FROM {q}; {insert}")
    raw = [dump.database(p)["tables"][name + "_data"] for p in stores]
    assert raw[0] != raw[1]
    left, right = (dump.database(p, fts="logical") for p in stores)
    assert [r["term"] for r in left["tables"][name + "_data"]["rows"]] == ["alpha", "beta"]
    assert not list(changes("store.db", left, right, ""))


EXTERNAL = "CREATE VIRTUAL TABLE f USING fts5(body, content='m', content_rowid='id')"
INTERNAL = "CREATE VIRTUAL TABLE f USING fts5(body)"


@pytest.mark.parametrize(
    ("ddl", "shadow"),
    [(d, s) for d in (EXTERNAL, INTERNAL) for s in ("idx", "data", "config", "docsize")]
    + [(INTERNAL, "content")],
)
def test_missing_shadow_is_a_labelled_failure(tmp_path: Path, ddl: str, shadow: str) -> None:
    """GFTS-03: a declared FTS5 table missing any shadow never yields an unchecked byte dump.

    _data, _idx and _config always exist, so their absence raises before any row is read. Whether
    _content and _docsize must exist depends on the table's options: without them, either a read
    or a check fails (labelled), or rank=1 records SQLite's corruption verdict as evidence.
    """
    store = tmp_path / "store.db"
    index = "INSERT INTO m VALUES(1, 'alpha'); INSERT INTO f(f) VALUES('rebuild');"
    _empty_index(
        store,
        ddl,
        (index if ddl == EXTERNAL else "INSERT INTO f VALUES('alpha');") + f"DROP TABLE f_{shadow};",
    )
    if shadow in _FTS5_REQUIRED:
        with pytest.raises(
            FtsCheckUnavailable, match=rf"{store.name}: FTS5 table 'f': SQLite kinds .*'f_{shadow}': None"
        ):
            dump.database(store, fts="logical")
        return
    try:
        image = dump.database(store, fts="logical")
    except FtsCheckUnavailable as e:
        assert f"{store.name}: FTS5 table 'f': " in str(e)
    else:
        checks = {r["check"]: r["result"] for r in image["tables"]["f_idx"]["rows"]}
        assert checks["integrity-check rank=1"].startswith("SQLITE_CORRUPT"), checks


def test_missing_idx_with_unindexed_row(tmp_path: Path) -> None:
    """GFTS-03 witness: _idx dropped, then a row that was never indexed; rank=1 rejects it."""
    store = tmp_path / "store.db"
    _empty_index(store, EXTERNAL, "DROP TABLE f_idx; INSERT INTO m VALUES(1, 'not indexed');")
    with _connect(store) as db, pytest.raises(sqlite3.DatabaseError):
        db.execute("INSERT INTO f(f, rank) VALUES('integrity-check', 1)")
    with pytest.raises(FtsCheckUnavailable, match=r"'f_idx': None.*required shadow table is missing"):
        dump.database(store, fts="logical")


def test_other_modules_and_orphans_keep_bytes(tmp_path: Path) -> None:
    """Only a declared fts5 module qualifies: fts4/rtree shadows and orphaned suffixes stay exact."""
    home = tmp_path / "home"
    home.mkdir()
    with _connect(home / "store.db") as db:
        db.executescript(
            "CREATE VIRTUAL TABLE g USING fts4(body); INSERT INTO g VALUES('alpha');"
            "CREATE VIRTUAL TABLE r USING rtree(id, a, b); INSERT INTO r VALUES(1, 0, 1);"
            "CREATE VIRTUAL TABLE gone USING fts5(body); DROP TABLE gone;"
            "CREATE TABLE gone_data(id INTEGER PRIMARY KEY, block BLOB);"
            "INSERT INTO gone_data VALUES(10, x'00');"
            "CREATE TABLE gone_idx(segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID;"
            "CREATE TABLE gone_config(k PRIMARY KEY, v) WITHOUT ROWID;"
        )
    assert snapshot(home, fts="logical") == snapshot(home)


def test_virtual_declaration() -> None:
    assert virtual_declaration("CREATE VIRTUAL TABLE main.\xa0 USING fts5(a)") == ("\xa0", "fts5")
    assert virtual_declaration("CREATE VIRTUAL TABLE f USING \ufeffFTS5(a)") == ("f", "fts5")
    assert virtual_declaration("CREATE VIRTUAL TABLE f USING fts5\ufeff(a)") == ("f", "fts5\ufeff")
    assert virtual_declaration("CREATE VIRTUAL TABLE f\xa0USING fts5(a)") is None


# Every table-valued PRAGMA name a schema read could reach: each is a valid ordinary table name.
PRAGMA_NAMES = ("pragma_table_list", "pragma_table_info", "pragma_table_xinfo")


def test_pragma_named_ordinary_tables(tmp_path: Path) -> None:
    """GFTS-04: tables named like table-valued PRAGMAs never stand in for SQLite's classification.

    An unqualified FROM pragma_table_list reads a main-schema table of that name; this store has
    no FTS index at all, so the logical dump is the byte dump.
    """
    home = tmp_path / "home"
    home.mkdir()
    with _connect(home / "store.db") as db:
        for name in PRAGMA_NAMES:
            db.execute(f"CREATE TABLE {name}(x)")
            db.execute(f"INSERT INTO {name} VALUES(1)")
        kinds = {name: kind for _, name, kind, *_ in db.execute("PRAGMA main.table_list")}
        assert all(kinds[name] == "table" for name in PRAGMA_NAMES)
    assert snapshot(home, fts="logical") == snapshot(home)
    assert set(snapshot(home)["store.db"]["tables"]) == set(PRAGMA_NAMES)


def test_pragma_named_fts5_table(tmp_path: Path) -> None:
    """GFTS-04 witness: an FTS5 table named pragma_table_list, equal content, another layout."""
    q = "pragma_table_list"
    stores = [tmp_path / "fresh.db", tmp_path / "rewritten.db"]
    insert = f"INSERT INTO {q} VALUES('alpha');"
    for store, history in zip(stores, ("", f"DELETE FROM {q}; {insert}"), strict=True):
        with _connect(store) as db:
            db.executescript(f"CREATE VIRTUAL TABLE {q} USING fts5(body); {insert} {history}")
            kinds = {name: kind for _, name, kind, *_ in db.execute("PRAGMA main.table_list")}
            assert kinds[q] == "virtual"
            assert all(kinds[f"{q}_{suffix}"] == "shadow" for suffix in _FTS5_REQUIRED)
            db.execute(f"INSERT INTO {q}({q}, rank) VALUES('integrity-check', 1)")
            assert db.execute(f"SELECT body FROM {q} WHERE {q} MATCH 'alpha'").fetchall() == [("alpha",)]
    raw = [dump.database(p)["tables"][q + "_data"] for p in stores]
    assert raw[0] != raw[1]
    left, right = (dump.database(p, fts="logical") for p in stores)
    assert [r["term"] for r in left["tables"][q + "_data"]["rows"]] == ["alpha"]
    assert {r["result"] for r in left["tables"][q + "_idx"]["rows"]} == {"ok"}
    assert not list(changes("store.db", left, right, ""))
