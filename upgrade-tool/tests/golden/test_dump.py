import sqlite3
from contextlib import closing

import pytest
from dump import snapshot


def test_exact_bytes_and_live_wal(tmp_path):
    text = b"\xef\xbb\xbfline\r\n"
    (tmp_path / "file").write_bytes(text)
    (tmp_path / "binary").write_bytes(b"\xff")
    tree = snapshot(tmp_path)
    assert tree["file"]["text"].encode() == text
    assert "sha256" in tree["binary"]
    (tmp_path / "store").write_bytes(b"SQLite format 3\0")
    (tmp_path / "store-wal").write_bytes(b"pending")
    with pytest.raises(ValueError, match="live WAL"):
        snapshot(tmp_path)


def test_persistent_settings_and_keys(tmp_path):
    p = tmp_path / "store"
    with closing(sqlite3.connect(p)) as db:
        db.executescript("""
            PRAGMA page_size=8192; PRAGMA auto_vacuum=FULL; PRAGMA encoding='UTF-16le';
            PRAGMA journal_mode=WAL; PRAGMA application_id=456; PRAGMA user_version=123;
            CREATE TABLE t(a,b, PRIMARY KEY(b,a)) WITHOUT ROWID;
            CREATE TABLE items(x); INSERT INTO items(rowid,x) VALUES(9, 'example');
        """)
    before = p.read_bytes()
    entry = snapshot(tmp_path)["store"]
    assert entry["pragmas"] == {
        "page_size": 8192,
        "encoding": "UTF-16le",
        "auto_vacuum": 1,
        "application_id": 456,
        "user_version": 123,
        "journal_mode": "wal",
    }
    assert entry["tables"]["t"]["primary_key"] == ["b", "a"]
    assert entry["tables"]["items"]["rowids"] == [9]
    assert p.read_bytes() == before and list(tmp_path.iterdir()) == [p]
