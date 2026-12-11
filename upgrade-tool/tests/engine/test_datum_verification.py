"""Per-datum gates, notices, relative verification, and verbatim-copy contracts."""

import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, rolled_back

from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import (
    HomeView,
    Migration,
    Notice,
    Owed,
    ReadOnlyViewError,
    Step,
    StepContext,
    UpgradeError,
    VerificationError,
)
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, rollback, run


def migration(apply: Callable[[StepContext], None]) -> Migration:
    return Migration("0.22.0", "0.22.2", (Step("s", "s", "root", lambda c: True, apply),))


def apply_to(root: Path, apply: Callable[[StepContext], None]) -> None:
    run(discover(root), [migration(apply)], reporter=Reporter(), evidence=None)


@pytest.mark.parametrize(
    ("target", "level", "skip"),
    [
        ("0.22.2", "0.22.1", True),
        ("0.22.1", "0.22.2", False),
        ("0.22.2", "0.22.2", False),
        ("0.22.2", None, False),
    ],
)
def test_level(tmp_path: Path, target: str, level: str | None, skip: bool) -> None:
    for name in ("p", "q"):
        (tmp_path / "profiles" / name).mkdir(parents=True)

    class Levels:
        def later_than(self, home: str, datum: str, release: str) -> bool:
            assert datum == "test"
            assert release == target
            return skip and home == "profile:p"

    def needed(c: StepContext) -> bool:
        if skip and c.home.id == "profile:p":
            pytest.fail("must not evaluate needed")
        return True

    s = Step("s", "s", "each-home", needed, lambda c: c.home.write_text("done", "ok"), datum="test")
    reporter = Reporter()
    run(
        discover(tmp_path),
        [Migration("0.22.2" if target == "0.22.1" else "0.22.0", target, (s,))],
        reporter=reporter,
        evidence=Levels(),
    )
    assert (tmp_path / "profiles/p/done").exists() != skip
    assert (tmp_path / "profiles/q/done").is_file() and (tmp_path / "done").is_file()
    assert [kw["skipped"] for e, _, kw in reporter.events if e == "step_finished"] == [False, skip, False]
    log = Journal(tmp_path / ".upgrade/journal.jsonl")
    assert [r["data"]["skipped"] for r in log.records if r["type"] == "STEP_DONE"] == [False, skip, False]


def test_notices(tmp_path: Path) -> None:
    (tmp_path / "profiles/p").mkdir(parents=True)
    notice = Notice("n", "each-home", "plugin", "install", lambda h: h.exists("flag"))
    (tmp_path / "profiles/p/flag").touch()
    r = Reporter()
    chain = [
        Migration("a", "b", notices=(notice,)),
        Migration("b", "c", migration(lambda c: c.home.create("flag")).steps, notices=(notice,)),
    ]
    result = run(discover(tmp_path), chain, reporter=r, evidence=None)
    assert result.owed == (
        Owed("a__b", "profile:p", "plugin", "install"),
        Owed("b__c", "root", "plugin", "install"),
        Owed("b__c", "profile:p", "plugin", "install"),
    )
    assert r.events[-1][1][-1] == result.owed
    assert [a[-1] for e, a, _ in r.events if e == "migration_started"] == [0, 1]
    assert [a for e, a, _ in r.events if e == "committing"] == [(0,), (1,)]


def test_failing_notice(tmp_path: Path) -> None:
    def apply(c: StepContext) -> None:
        c.home.create("flag")
        c.owe("x", "y")

    def bad(view: HomeView) -> bool:
        view.remove("flag")
        return False

    notices = (Notice("ok", "root", "x", "z", lambda h: True), Notice("bad", "root", "x", "unused", bad))
    r = Reporter()
    with rolled_back(ReadOnlyViewError):
        run(
            discover(tmp_path),
            [Migration("a", "b", migration(apply).steps, notices=notices)],
            reporter=r,
            evidence=None,
        )
    assert r.events[-1][1] == (0, 1, ())
    assert not (tmp_path / "flag").exists()


def test_document_baseline(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text("x: 1\nx: 2\n")
    (tmp_path / "bad.json").write_text("{")

    def edit(c: StepContext) -> None:
        c.home.write_text("config.yaml", "x: 2\nx: 3\n")
        c.home.write_text("bad.json", "[")

    apply_to(tmp_path, edit)
    assert (tmp_path / "bad.json").read_text() == "["
    with rolled_back(VerificationError):
        apply_to(tmp_path, lambda c: c.home.write_text("config.yaml", "x: ["))
    assert (tmp_path / "config.yaml").read_text() == "x: 2\nx: 3\n"
    (tmp_path / "good.json").write_text("{}")
    with rolled_back(VerificationError):
        apply_to(tmp_path, lambda c: c.home.write_text("good.json", "["))
    assert (tmp_path / "good.json").read_text() == "{}"


def test_fk_rebuild(tmp_path: Path) -> None:
    path = tmp_path / "store"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(
            "create table p(id integer primary key); create table kid(id references p); "
            "insert into kid(rowid,id) values(17,9)"
        )

    def rebuild(c: StepContext) -> None:
        c.home.store("store").executescript(
            "alter table kid rename to old; create table kid(id references p); "
            "insert into kid(rowid,id) select rowid,id from old; drop table old"
        )

    apply_to(tmp_path, rebuild)
    before = path.read_bytes()
    with rolled_back(VerificationError, match=r"kid.*18"):
        apply_to(tmp_path, lambda c: c.home.store("store").execute("insert into kid values(22)"))
    assert path.read_bytes() == before


def test_without_rowid_fk_identity(tmp_path: Path) -> None:
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript('create table p(id integer primary key); '
                         'create table c(k text primary key, v references p) without rowid; '
                         "insert into c values('first', 77)")
    before = path.read_bytes()
    with rolled_back(VerificationError, match='second'):
        apply_to(tmp_path, lambda c: c.home.store('store').execute("insert into c values('second', 88)"))
    assert path.read_bytes() == before


def test_preexisting_damage(tmp_path: Path) -> None:
    path = tmp_path / "damaged.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("pragma page_size=1024; create table t(x);")
        db.executemany("insert into t values(?)", [(b"x" * 800,)] * 40)
    with path.open("r+b") as f:
        f.seek(16 * 1024)
        f.write(b"\x00" * 1024)
    before = path.read_bytes()
    with pytest.raises(MigrationRolledBackError, match=r"damaged.db.*damaged before") as exc:
        apply_to(tmp_path, lambda c: c.home.store("damaged.db"))
    assert isinstance(exc.value.cause, UpgradeError) and not isinstance(exc.value.cause, VerificationError)
    assert path.read_bytes() == before


def test_hash_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "large").write_bytes(b"z" * (2**20))
    hashed = []
    real = txn.sha256_file

    def count(p: Path) -> str:
        hashed.append(p)
        return real(p)

    monkeypatch.setattr(txn, "sha256_file", count)
    apply_to(tmp_path, lambda c: c.home.write_bytes("large", b"y" * (2**20)))
    assert len(hashed) == 1


def copy_edit(c: StepContext) -> None:
    c.home.write_text("source", "malformed")
    c.home.copy("source", "new/deep/items.json")
    assert c.home.read_bytes("new/deep/items.json") == b"malformed"
    with pytest.raises(FileExistsError):
        c.home.copy("source", "new/deep/items.json")
    with pytest.raises(FileNotFoundError):
        c.home.copy("absent", "bad")
    with pytest.raises(IsADirectoryError):
        c.home.copy("new", "bad")


def test_copy_recovery(tmp_path: Path) -> None:
    import os

    source = tmp_path / "source"
    source.write_text("before")
    i = discover(tmp_path)
    with readonly_views(i) as views, pytest.raises(ReadOnlyViewError):
        views[0].copy("source", "bad")
    result = subprocess.run(
        [sys.executable, __file__, tmp_path],
        env=os.environ | {"HERMES_UPGRADE_CRASH_IN_OP": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 70, result.stderr
    recover(i, reporter=Reporter())
    assert (tmp_path / "new/deep/items.json").read_bytes() == b"malformed"
    rollback(i, reporter=Reporter())
    assert source.read_bytes() == b"before" and not (tmp_path / "new").exists()


if __name__ == "__main__":
    apply_to(Path(sys.argv[1]), copy_edit)
