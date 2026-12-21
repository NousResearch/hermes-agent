"""Modes, permission holds and the UID cursor at the writable open (review round S7R-01..S7R-05)."""

import dataclasses
import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from test_0_23_2 import PAIRS, _cache_state, _only
from test_state_open import CACHE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run

posix = pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")


def _source(target: str) -> str:
    return RELEASES[RELEASES.index(target) - 1]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _identity(path: Path) -> tuple:
    st = path.stat()
    return path.read_bytes(), st.st_mode, st.st_ino, st.st_mtime_ns


def _integrity(path: Path) -> list:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("PRAGMA integrity_check").fetchall()


# S7R-01. The floor holder lets sqlite3.connect create the main and never chmods it, so SQLite's
# 0644 under the release's umask is the stored mode (v2026.8.13:hermes_state.py:2983-3003). The
# engine reads every stage back, so a mode without owner read gains owner read only (Q09).
FLOOR = ("0.20.1", "0.20.6", "0.21.0", "0.21.1", "0.21.2")
FRESH_MODES = (
    (0o022, 0o644), (0o002, 0o644), (0o000, 0o644), (0o027, 0o640), (0o277, 0o400),
    (0o400, 0o644), (0o477, 0o600), (0o777, 0o400),
)


@posix
@pytest.mark.parametrize("target", FLOOR)
@pytest.mark.parametrize(("mask", "expected"), FRESH_MODES, ids=[oct(m) for m, _ in FRESH_MODES])
def test_fresh_floor_main_mode(tmp_path: Path, target: str, mask: int, expected: int) -> None:
    move = _only(_source(target), target, mask)
    main = tmp_path / "state.db"
    try:
        assert execute(tmp_path, move) == [False]
        assert _mode(main) == expected
        assert _integrity(main) == [("ok",)]
        before = _identity(main)
        assert execute(tmp_path, move) == [True]
        assert _identity(main) == before
    finally:
        for path in (tmp_path / "cache", main):
            if path.exists():
                path.chmod(0o700 if path.is_dir() else 0o600)


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.21.2"))
def test_fresh_floor_restrictive_umask_recovers_after_crash(tmp_path: Path, target: str) -> None:
    # The crash lands after the first commit rename (HERMES_UPGRADE_CRASH_IN_OP=0); recovery rolls the
    # fresh store forward with the published mode and a rerun has nothing left to do.
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_open_modes import execute,_only,Path,sys; "
            "execute(Path(sys.argv[1]), _only(sys.argv[2], sys.argv[3], 0o477))",
            str(tmp_path),
            _source(target),
            target,
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    outcome = recover(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert outcome and outcome.outcome == "completed"
    main = tmp_path / "state.db"
    assert _mode(main) == 0o600
    assert _integrity(main) == [("ok",)]
    assert execute(tmp_path, _only(_source(target), target, 0o477)) == [True]


def _held(root: Path, target: str) -> str:
    install = discover(root)
    move = _only(_source(target), target)
    with pytest.raises(MigrationRolledBackError) as caught:
        run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    return str(caught.value)


HEALTHY = ("0.20.1", "0.21.1", "0.21.3", "0.22.6", "0.23.2", "1.0.2")


# S7R-02 (Q10). Every target restores owner read and write on its own regular store before it connects.
# The engine cannot read such a store without changing the original first, so it holds it unchanged
# and names the repair; once owner read is back the same open runs normally.
@posix
@pytest.mark.parametrize("target", HEALTHY)
@pytest.mark.parametrize("stored", (0o000, 0o200, 0o044), ids=("mode-000", "mode-200", "mode-044"))
def test_healthy_store_without_owner_read_is_held_with_the_repair_named(
    tmp_path: Path, target: str, stored: int
) -> None:
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    before = main.read_bytes(), main.stat().st_ino, main.stat().st_mtime_ns
    main.chmod(stored)
    try:
        message = _held(tmp_path, target)
        assert "Q01: Cannot establish a readable state.db schema" in message
        assert "chmod u+rw state.db" in message
        assert _mode(main) == stored
        assert not list(tmp_path.glob("state.db.*.bak"))
    finally:
        main.chmod(0o600)
    assert (main.read_bytes(), main.stat().st_ino, main.stat().st_mtime_ns) == before
    assert _integrity(main) == [("ok",)]
    assert execute(tmp_path, move) == [True]


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.23.2", "1.0.2"))
def test_unreadable_store_of_another_user_names_no_repair(tmp_path: Path, target: str, monkeypatch) -> None:
    # Control: the release's chmod fails on a file it does not own, so its open fails too. Ownership is
    # a stored fact the view reports; present state.db as another user's.
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    before = main.read_bytes()
    info = View.info

    def foreign(view, rel="", **kwargs):
        entry = info(view, rel, **kwargs)
        if rel == "state.db" and entry is not None:
            entry = dataclasses.replace(entry, uid=os.geteuid() + 1, owned_by_effective_user=False)
        return entry

    monkeypatch.setattr(View, "info", foreign)
    main.chmod(0)
    try:
        message = _held(tmp_path, target)
        assert "Q01: Cannot establish a readable state.db schema; original family retained." in message
        assert "chmod" not in message
        assert _mode(main) == 0
    finally:
        main.chmod(0o600)
    assert main.read_bytes() == before


# S7R-03. mkstemp creates the leaf 0600 under the umask and the release never chmods it
# (v2026.8.13:hermes_state_schema.py:516-530 .. v1.0.2:persistence/sqlite/_schema.py:833-840).
# A leaf without owner read cannot be staged; it is not written (Q08).
LEAF = ((0o022, 0o600), (0o066, 0o600), (0o200, 0o400), (0o100, 0o600), (0o400, None), (0o600, None))


@posix
@pytest.mark.parametrize(("source", "target"), (("0.20.0", "0.20.1"), *PAIRS))
@pytest.mark.parametrize(("mask", "leaf"), LEAF, ids=[oct(m) for m, _ in LEAF])
def test_cache_leaf_mode_follows_the_umask(
    tmp_path: Path, source: str, target: str, mask: int, leaf: int | None
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(0o700)
    move = _only(source, target, mask)
    try:
        assert execute(tmp_path, move) == [False]
        assert _cache_state(cache) == (0o700, [] if leaf is None else ["schema_columns.json"])
        if leaf is not None:
            assert _mode(tmp_path / CACHE) == leaf
        def seen() -> tuple:
            return _cache_state(cache), (tmp_path / CACHE).stat().st_mtime_ns if leaf is not None else None

        before = seen()
        assert execute(tmp_path, move) == [True]
        assert seen() == before
    finally:
        cache.chmod(0o700)
        if (tmp_path / CACHE).exists():
            (tmp_path / CACHE).chmod(0o600)
        (tmp_path / "state.db").chmod(0o600)


# S7R-05. The tags start an absent UID cursor at the implicit 0 and save it only after a processed
# window (v0.21.6/v0.22.1:hermes_state_schema.py:1121-1137, v0.22.3:1152-1168,
# v1.0.2:persistence/sqlite/_schema.py:1364-1380): absent and a stored '0' are different states.
UID_TARGETS = ("0.21.6", "0.22.1", "0.22.3", "1.0.2")
CURSOR = "message_uid_backfill_id"
DONE = "message_uid_backfill"
FAR = (2**63 - 1) // 2000 * 2000 + 5


@pytest.mark.parametrize("target", UID_TARGETS)
@pytest.mark.parametrize("stored", (None, "0"), ids=("absent", "stored-zero"))
def test_unbindable_only_window_keeps_the_cursor_state(
    tmp_path: Path, target: str, stored: str | None
) -> None:
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        stamp = db.execute("SELECT version FROM schema_version").fetchone()[0]
        db.execute("UPDATE schema_version SET version=?", (stamp - 1,))
        db.execute("DELETE FROM state_meta WHERE key IN (?,?)", (DONE, CURSOR))
        if stored is not None:
            db.execute("INSERT INTO state_meta(key,value) VALUES(?,?)", (CURSOR, stored))
        db.execute("INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)")
        db.execute(
            "INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(?,'s','user','x',0)", (FAR,)
        )
        db.execute("UPDATE messages SET message_uid=NULL")
    assert execute(tmp_path, move) == [False]
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        assert db.execute("SELECT version FROM schema_version").fetchall() == [(stamp,)]
        assert db.execute("SELECT message_uid FROM messages").fetchall() == [(None,)]
        markers = db.execute("SELECT key,value FROM state_meta WHERE key IN (?,?)", (DONE, CURSOR)).fetchall()
    assert markers == ([] if stored is None else [(CURSOR, stored)])
    before = _identity(main)
    assert execute(tmp_path, move) == [True]
    assert _identity(main) == before
