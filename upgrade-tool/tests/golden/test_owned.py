"""One ownership boundary per changed cell, including predicates and disjoint homes."""

import sqlite3
from contextlib import closing

import harness as h
import pytest
from dump import compare_modes

SEED = "0.23.0"


def test_evidence():
    assert h.pass_pairs("state-open", "0.23.1") == h.pairs("0.23.1")
    assert h.pass_pairs("room-open", "0.23.1") == h.pairs("0.23.1", "rich")
    assert h.pass_pairs("state-open", "0.21.4") == h.pairs("0.21.4")
    assert not h.pass_pairs("desktop-lift", "0.23.1")


def test_partition(tmp_path):
    root = h.stage(SEED, SEED, tmp_path)
    store = root / "profiles/fixture/state.db"
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript("""
            UPDATE messages SET timestamp=77,role='changed' WHERE id IN (1,2);
            CREATE TABLE extra(a); INSERT INTO extra(rowid,a) VALUES(37,'value');
            CREATE VIEW another AS SELECT * FROM extra;
            PRAGMA user_version=928;
        """)
    (root / "added").touch()
    (root / "config.yaml").unlink()
    if compare_modes():
        store.chmod(store.stat().st_mode ^ 0o100)
    selectors = [
        h.Owned("added"),
        h.Owned(
            "state.db",
            objects=["extr*"],
            tables=["extra"],
            columns={"messages": ["timestamp"]},
            rows={"messages": lambda r: r["id"] == 1},
        ),
    ]
    diffs = h.differences(root, SEED, SEED, data=["**"])
    assert diffs == h.differences(root, SEED, SEED, data=["**"])
    cells = [d for d in diffs if d.object_name == "messages" and d.kind == "row_differs"]
    assert [d.key for d in cells] == [{"id": 1}, {"id": 2}]
    assert cells[0].home == "profile:fixture" and cells[0].path == "state.db"
    assert cells[0].columns["timestamp"][0] == 77.0
    assert any(d.key == {"rowid": 37} and d.kind == "row_extra" for d in diffs)
    for diff in diffs:
        yes, no = diff.partition(selectors)
        if diff.kind == "row_differs":
            a, b = (set(x.columns) if x else set() for x in (yes, no))
            assert not a & b and a | b == set(diff.columns)
        else:
            assert bool(yes) != bool(no)
    with pytest.raises(AssertionError) as ours:
        h.assert_owned_matches(root, SEED, SEED, owned=selectors)
    with pytest.raises(AssertionError) as theirs:
        h.assert_rest_untouched(root, SEED, SEED, owned=selectors)
    for marker in ("added:", "::extra ", '"timestamp": 77'):
        assert marker in str(ours.value)
    for marker in ("config.yaml:", "another", "user_version", "changed"):
        assert marker not in str(ours.value) and marker in str(theirs.value)
    assert '"id": 2' not in str(ours.value)
    assert "::extra " not in str(theirs.value)


def test_selective_step(tmp_path):
    root = h.stage(SEED, SEED, tmp_path)
    target = "0.23.1"
    owned = [h.Owned("state.db", tables=["schema_version"])]
    for path in root.rglob("state.db"):
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute("UPDATE schema_version SET version=33")
    h.assert_owned_matches(root, SEED, target, owned=owned)
    h.assert_rest_untouched(root, SEED, SEED, owned=owned)
    assert h.compare(root, SEED, target, data=["**"])
    with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
        db.execute("PRAGMA application_id=123")
    h.assert_owned_matches(root, SEED, target, owned=owned)
    with pytest.raises(AssertionError, match="application_id"):
        h.assert_rest_untouched(root, SEED, SEED, owned=owned)


def test_source_is_not_a_replay(tmp_path):
    root = h.stage("0.20.0", "0.20.4", tmp_path)
    (root / "install_id").write_bytes(b"a" * 32 + b"\n")
    h.assert_matches(root, "0.20.0", "0.20.4", data=["install_id"])
    with pytest.raises(AssertionError, match="install_id"):
        h.assert_rest_untouched(root, "0.20.0", "0.20.4", owned=[])
