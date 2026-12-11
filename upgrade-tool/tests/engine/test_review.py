"""Regression cases for hot stores, relocation, links and resource lifetimes."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step, StepContext
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import NoBaselineError, finalize, recover, rollback, run, status


def edit(c: StepContext) -> None:
    if c.home.store_exists("db"):
        db = c.home.store("db")
        db.execute("insert into t values('edit')")
    else:
        c.home.write_text("config.yaml", "edited: true\n")


def upgrade(root: Path) -> None:
    run(
        discover(root),
        [Migration("a", "b", (Step("edit", "edit", "root", lambda c: True, edit),))],
        reporter=Reporter(),
        evidence=None,
    )


def crash(root: Path, **hook: int) -> None:
    r = subprocess.run(
        [sys.executable, __file__, root],
        capture_output=True,
        text=True,
        env=os.environ | {"HERMES_UPGRADE_" + k: str(v) for k, v in hook.items()},
    )
    assert r.returncode == 70, r.stderr


def test_hot_journal(tmp_path: Path) -> None:
    db = tmp_path / "db"
    with closing(sqlite3.connect(db, autocommit=True)) as c:
        c.execute("create table t(x)")
        c.execute(
            "with recursive n(i) as (values(1) union all select i+1 from n where i<100) "
            "insert into t select printf('%01000d',i) from n"
        )
        rows = c.execute("select x from t order by rowid").fetchall()
    clean = db.read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sqlite3,os,sys; c=sqlite3.connect(sys.argv[1], "
            "autocommit=True); c.execute('pragma journal_mode=delete'); c.execute('pragma cache_size=1'); "
            "c.execute('begin immediate'); c.execute(\"update t set x=replace(x,'0','9')\"); os._exit(0)",
            db,
        ],
        check=True,
    )
    journal = tmp_path / "db-journal"
    before = db.read_bytes(), journal.read_bytes()
    assert before[0] != clean and len(before[1]) > 0
    i = discover(tmp_path)
    with readonly_views(i) as views:
        reader = views[0].store_reader("db")
        assert reader.execute("select x from t order by rowid").fetchall() == rows
    with pytest.raises(sqlite3.ProgrammingError):
        reader.execute("select 1")
    assert not (tmp_path / '.upgrade').exists()
    assert (db.read_bytes(), journal.read_bytes()) == before
    upgrade(tmp_path)
    post = db.read_bytes()
    log = tmp_path / ".upgrade/journal.jsonl"
    first_done = next(r["seq"] for r in Journal(log).records if r["type"] == "OP_DONE")
    rollback(i, reporter=Reporter())
    assert (db.read_bytes(), journal.read_bytes()) == before
    crash(tmp_path, CRASH_AFTER=len(Journal(log).records) + first_done)
    recover(i, reporter=Reporter())
    assert db.read_bytes() == post and not journal.exists()
    with closing(sqlite3.connect(db, autocommit=True)) as c:
        assert c.execute("select x from t order by rowid").fetchall() == [*rows, ("edit",)]
        assert c.execute("pragma integrity_check").fetchall() == [("ok",)]
    rollback(i, reporter=Reporter())
    assert (db.read_bytes(), journal.read_bytes()) == before


@pytest.mark.parametrize("point", ["intent", "rename", "committed"])
def test_relocation(tmp_path: Path, point: str) -> None:
    root = tmp_path / "start"
    root.mkdir()
    (root / "config.yaml").write_bytes(b"old: true\n")
    if point == "committed":
        upgrade(root)
    elif point == "rename":
        crash(root, CRASH_IN_OP=0)
    else:
        upgrade(root)
        seq = next(
            r["seq"] for r in Journal(root / ".upgrade/journal.jsonl").records if r["type"] == "COMMIT_INTENT"
        )
        rollback(discover(root), reporter=Reporter())
        import shutil

        shutil.rmtree(root / ".upgrade")
        crash(root, CRASH_AFTER=seq)
    assert str(root).encode() not in (root / ".upgrade/journal.jsonl").read_bytes()
    moved = tmp_path / "relocated"
    os.replace(root, moved)  # noqa: PTH105
    i = discover(moved)
    assert bool(status(i).pending) == (point != "committed")
    recover(i, reporter=Reporter())
    assert (moved / "config.yaml").read_bytes() == b"edited: true\n"
    rollback(i, reporter=Reporter())
    assert (moved / "config.yaml").read_bytes() == b"old: true\n"
    assert not root.exists()


def test_link_targets(tmp_path: Path) -> None:
    require(tmp_path, 'symlinks')
    root = tmp_path / "home"
    profile = root / "profiles/p"
    profile.mkdir(parents=True)
    (root / ".env").write_text("before")
    link = profile / '.env'
    link.symlink_to(Path('../../.env'))
    original = os.readlink(link), link.lstat().st_ino  # noqa: PTH115 -- literal stored target
    assert link.read_bytes() == b'before', original
    (root / 'absolute').symlink_to(root / '.env')
    (root / "dir").mkdir()
    (root / "linked").symlink_to("dir", target_is_directory=True)
    (root / "dangling").symlink_to(Path("linked/new"))

    def apply(c: StepContext) -> None:
        h = c.homes[1]
        assert h.writable(".env") == c.root.writable(".env") == c.root.writable('absolute')
        h.write_text(".env", "after")
        assert c.root.read_text(".env") == h.read_text(".env") == "after"
        assert not c.root.exists("dangling")
        c.root.create("dangling").write_bytes(b"new")
        assert c.root.read_bytes("linked/new") == b"new"
        c.root.move("dangling", "moved")
        c.root.remove("linked")

    i = discover(root)
    run(
        i,
        [Migration("a", "b", (Step("s", "s", "root", lambda c: True, apply),))],
        reporter=Reporter(),
        evidence=None,
    )
    ops = next(
        r["data"]["operations"]
        for r in Journal(root / ".upgrade/journal.jsonl").records
        if r["type"] == "COMMIT_INTENT"
    )
    assert sum(op["kind"] == "REPLACE" for op in ops) == 1
    assert link.read_bytes() == b'after'
    assert (os.readlink(link), link.lstat().st_ino) == original  # noqa: PTH115 -- literal stored target
    assert link.is_symlink() and (root / "moved").is_symlink()
    assert (root / "dir/new").read_bytes() == b"new" and not (root / "linked").is_symlink()
    rollback(i, reporter=Reporter())
    assert (os.readlink(link), link.lstat().st_ino) == original  # noqa: PTH115 -- literal stored target
    assert link.read_text() == "before" and (root / "dangling").is_symlink()
    external = tmp_path / "dotfiles/real.yaml"
    external.parent.mkdir()
    external.write_bytes(b"old: true\n")
    (root / "config.yaml").symlink_to(external)
    crash(root, CRASH_IN_OP=0)
    assert list(external.parent.glob(".hermes-upgrade-*"))
    recover(i, reporter=Reporter())
    backup, = status(i).backup_locations
    assert backup.is_relative_to(external.parent) and backup.read_bytes() == b'old: true\n'
    assert external.read_bytes() == b"edited: true\n" and (root / "config.yaml").is_symlink()
    rollback(i, reporter=Reporter())
    assert external.read_bytes() == b"old: true\n" and not list(external.parent.glob(".hermes-upgrade-*"))


@pytest.mark.parametrize("command", ["run", "recover", "rollback", "finalize"])
def test_probe_cleanup_and_pristine_status(tmp_path: Path, command: str) -> None:
    i = discover(tmp_path)
    assert not status(i).committed and not list(tmp_path.iterdir())
    p = tmp_path / ".upgrade/probe/leaked/private"
    for d in (p.parents[2], p.parents[1], p.parent):
        d.mkdir(mode=0o700)
    p.touch()
    match command:
        case "recover":
            recover(i, reporter=Reporter())
        case "rollback":
            with pytest.raises(NoBaselineError):
                rollback(i, reporter=Reporter())
        case "finalize":
            finalize(i)
        case "run":
            run(i, [], reporter=Reporter(), evidence=None)
    assert not p.exists()


if __name__ == "__main__":
    upgrade(Path(sys.argv[1]))
