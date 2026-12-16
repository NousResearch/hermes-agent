"""FTS5 index pages are compared by meaning only when a caller asks for it."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from changes import Owned
from dump import compare_modes, snapshot
from harness import assert_matches, assert_owned_matches, compare, differences, expected, stage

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
    assert expected(LINEAGE, RELEASE)["state.db"]["tables"]["messages_fts_data"] is canonical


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
