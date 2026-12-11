import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
from harness import stage

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.home import discover


def tree(root: Path):
    return {
        p.relative_to(root): (
            p.lstat().st_mode,
            p.lstat().st_size,
            p.lstat().st_mtime_ns,  # even create-then-remove changes a directory
            sha256(p.read_bytes()).digest() if p.is_file() else None,
        )
        for p in (root, *root.rglob("*"))
    }


@pytest.mark.parametrize("config,state", [(32, None), (None, 24), (32, 24), (None, None), (58, 36)])
def test_boundaries(tmp_path, config, state):
    paths = []
    if config:
        (tmp_path / "config.yaml").write_text(f"_config_version: {config}")
        paths.append(("root", "config.yaml"))
    if state:
        with closing(sqlite3.connect(tmp_path / "state.db", autocommit=True)) as db:
            db.execute("create table schema_version(version integer)")
            db.execute("insert into schema_version values (?)", (state,))
            if state == 36:
                db.execute("create table future(x)")
        paths.append(("root", "state.db"))
    result = detect(discover(tmp_path))
    assert result.below_floor == (() if state == 36 else tuple(paths))
    assert result.too_new == (tuple(paths) if state == 36 else ())
    assert not result.allowed and result.no_evidence
    json.dumps(asdict(result))


def test_damaged(tmp_path):
    (tmp_path / "config.yaml").write_text("broken: [")
    (tmp_path / "state.db").write_bytes(b"SQLite format 3\0")
    (tmp_path / "projects.db").mkdir()
    result = detect(discover(tmp_path))
    assert set(result.unknown) == {("root", p) for p in ("config.yaml", "state.db", "projects.db")}
    assert not result.allowed
    assert all(result.level(*key) is None for key in result.unknown)


def test_mixed(tmp_path):
    root = stage("0.20.0", "1.0.2", tmp_path / "new")
    old = stage("0.20.0", "0.22.1", tmp_path / "old")
    (old / "profiles/fixture").rename(root / "profiles/older")
    installation = discover(root)
    before = tree(root)
    result = detect(installation)
    assert result.allowed and result.start == "0.22.1" and result.floor == "1.0.1"
    assert result.level("profile:older", "state.db") == "0.22.1"
    assert result.later_than("root", "config.yaml", "0.22.1")
    assert result.later_than("root", "state.db", "0.22.1")
    assert result.later_than("profile:older", "config.yaml", "0.22.2")
    assert result.at_least("0.23.1") and result.has("0.22.1:config")
    assert detect(installation, from_release="0.22.2").start == "0.22.2"
    late = detect(installation, from_release="0.22.3")
    assert not late.allowed and ("profile:older", "state.db") in late.conflicts
    assert tree(root) == before


def test_no_config_is_normal(tmp_path):
    root = stage("0.20.0", "0.20.0", tmp_path)
    (root / "config.yaml").unlink()
    result = detect(discover(root))
    assert result.allowed and not result.below_floor
    assert result.level("root", "config.yaml") is None
    assert result.level("root", "state.db") == "0.20.0"


def test_nearly_empty(tmp_path):
    (tmp_path / "SOUL.md").write_text("custom")
    (tmp_path / "auth.json").write_text("{")
    result = detect(discover(tmp_path))
    assert result.no_evidence and not result.allowed and not result.below_floor
    assert result.status("root", "state.db") == "absent"
    assert result.status("root", "auth.json") == "unknown"
    assert result.status("root", "SOUL.md") == "undated"
    (tmp_path / "auth.json").unlink()
    (tmp_path / "config.yaml").write_text("_config_version: 33")
    result = detect(discover(tmp_path))
    assert result.allowed and result.status("root", "config.yaml") == "known"


def test_wal_and_force(tmp_path):
    root = stage("0.20.0", "0.20.0", tmp_path)
    with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
        db.execute("pragma journal_mode=wal")
        db.execute("update schema_version set version=24")
        before = tree(root)
        result = detect(discover(root), force_older_data=True)
        assert result.below_floor == (("root", "state.db"),) and result.allowed
        assert tree(root) == before
