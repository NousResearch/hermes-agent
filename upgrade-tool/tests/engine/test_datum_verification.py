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
        def path_admissible(self, home: str, path: str) -> bool:
            return True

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
            "insert into kid(id) select id from old; drop table old"
        )

    apply_to(tmp_path, rebuild)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('select rowid,id from kid').fetchall() == [(1, 9)]
    before = path.read_bytes()
    with rolled_back(VerificationError, match='"kid" -> "p"'):
        apply_to(tmp_path, lambda c: c.home.store("store").execute("insert into kid values(22)"))
    assert path.read_bytes() == before


@pytest.mark.parametrize('declared_before', [False, True])
def test_fk_rebuild_preserves_two_old_orphans_not_a_third(tmp_path: Path, declared_before: bool) -> None:
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        constraint = ', FOREIGN KEY(a,b) REFERENCES parent' if declared_before else ''
        db.executescript('CREATE TABLE parent(a TEXT COLLATE NOCASE, b INT, PRIMARY KEY(a,b)); '
                         f'CREATE TABLE usage(a TEXT, b TEXT, tokens INT{constraint}); '
                         "INSERT INTO parent VALUES('good',1); "
                         "INSERT INTO usage(rowid,a,b,tokens) VALUES(80,'orphan','2',7), "
                         "(90,'orphan','2',8),(91,'GOOD','01',9)")

    def rebuild(c: StepContext) -> None:
        c.home.store('store').executescript(
            'ALTER TABLE usage RENAME TO old; '
            'CREATE TABLE usage(a TEXT,b TEXT,tokens INT PRIMARY KEY, '
            'FOREIGN KEY(a,b) REFERENCES parent) WITHOUT ROWID; '
            'INSERT INTO usage SELECT * FROM old; DROP TABLE old'
        )

    def rebuild_with_new_key(c: StepContext) -> None:
        rebuild(c)
        c.home.store('store').execute("INSERT INTO usage VALUES('new-orphan','2',10)")

    baseline = path.read_bytes()
    with rolled_back(VerificationError, match='"usage" -> "parent"'):
        apply_to(tmp_path, rebuild_with_new_key)
    assert path.read_bytes() == baseline

    apply_to(tmp_path, rebuild)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT tokens FROM usage ORDER BY tokens').fetchall() == [(7,), (8,), (9,)]
        assert db.execute('PRAGMA foreign_key_check').fetchall() == [('usage', None, 'parent', 0)] * 2
    before = path.read_bytes()

    def add_duplicate(c: StepContext) -> None:
        c.home.store('store').execute("INSERT INTO usage VALUES('orphan','2',10)")

    with rolled_back(VerificationError, match='"usage" -> "parent"'):
        apply_to(tmp_path, add_duplicate)
    assert path.read_bytes() == before


def test_fk_rebuild_protects_matched_inbound_constraint(tmp_path: Path) -> None:
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript('CREATE TABLE executions(id INT PRIMARY KEY); INSERT INTO executions VALUES(1); '
                         'CREATE TABLE incident(ref REFERENCES executions); INSERT INTO incident VALUES(1)')

    def rebuild(c: StepContext) -> None:
        c.home.store('store').executescript(
            'ALTER TABLE executions RENAME TO executions_pre_widen; '
            'CREATE TABLE executions(id INT PRIMARY KEY, status TEXT); '
            'INSERT INTO executions(id) SELECT id FROM executions_pre_widen; DROP TABLE executions_pre_widen'
        )

    baseline = path.read_bytes()
    with rolled_back(VerificationError):
        apply_to(tmp_path, rebuild)
    assert path.read_bytes() == baseline


def test_without_rowid_fk_identity(tmp_path: Path) -> None:
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript('create table p(id integer primary key); '
                         'create table c(k text primary key, v references p) without rowid; '
                         "insert into c values('first', 77)")
    before = path.read_bytes()
    with rolled_back(VerificationError, match='"c" -> "p"'):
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


@pytest.mark.parametrize('tamper', ['mode', 'content'], ids=['S01', 'S03'])
def test_rollback_checks_and_reseals_nested_directories(tmp_path, tamper):
    import os
    import stat

    from driver import require

    from hermes_upgrade.engine.recovery import ChangedPathError

    require(tmp_path, 'modes')
    outer = tmp_path / 'outer'
    inner = outer / 'inner'

    def apply(c):
        c.home.mkdir('outer', mode=0)
        c.home.mkdir('outer/inner', mode=0)
        c.home.write_text('outer/inner/file', 'published')

    apply_to(tmp_path, apply)
    outer.chmod(0o700)
    inner.chmod(0o700)
    if tamper == 'content':
        (inner / 'file').write_text('tampered')
        inner.chmod(0)
    outer.chmod(0)
    try:
        with pytest.raises(ChangedPathError):
            rollback(discover(tmp_path), reporter=Reporter())
        assert stat.S_IMODE(outer.stat().st_mode) == 0
        outer.chmod(0o700)
        if tamper == 'content':
            assert stat.S_IMODE(inner.stat().st_mode) == 0
    finally:
        if outer.exists():
            outer.chmod(0o700)
            if inner.exists():
                inner.chmod(0o700)
    assert (inner / 'file').read_text() == ('tampered' if tamper == 'content' else 'published')
    assert os.access(inner, os.X_OK)


def test_verification_does_not_seal_tampered_unmodified_descendant(tmp_path, monkeypatch):
    from driver import require

    from hermes_upgrade.engine.runner import RecoveryRequiredError

    require(tmp_path, 'modes')
    outer = tmp_path / 'outer'
    outer.mkdir()
    descendant = outer / 'data'
    descendant.write_text('original')
    original = txn.forward

    def tamper_after_install(op, i, **kwargs):
        original(op, i, **kwargs)
        if op['path'] == str(tmp_path / 'flag'):
            descendant.write_text('tampered')

    monkeypatch.setattr(txn, 'forward', tamper_after_install)

    def apply(c):
        c.home.write_text('flag', 'committed')
        c.home.chmod('outer', 0)

    try:
        with pytest.raises(RecoveryRequiredError):
            apply_to(tmp_path, apply)
        assert descendant.read_text() == 'tampered'
    finally:
        outer.chmod(0o700)


def test_interrupted_undo_supersedes_rollback_check(tmp_path):
    import os

    from driver import require

    require(tmp_path, 'modes')
    outer = tmp_path / 'outer'

    def apply(c):
        c.home.mkdir('outer', mode=0)
        c.home.write_text('outer/data', 'published')

    apply_to(tmp_path, apply)
    log = Journal(tmp_path / '.upgrade/journal.jsonl')
    # The next records are ROLLBACK_CHECK and UNDO_INTENT. The first undo op
    # reopens the seal and the second removes its child; recovery must not reseal it.
    seq = log.records[-1]['seq'] + 4
    try:
        proc = subprocess.run([sys.executable, __file__, tmp_path, 'undo'],
                              env=os.environ | {'HERMES_UPGRADE_CRASH_AFTER': str(seq)},
                              capture_output=True, check=False)
        assert proc.returncode == 70, proc.stderr
        recover(discover(tmp_path), reporter=Reporter())
        assert not outer.exists()
    finally:
        if outer.exists():
            outer.chmod(0o700)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == 'undo':
        rollback(discover(Path(sys.argv[1])), reporter=Reporter())
    else:
        apply_to(Path(sys.argv[1]), copy_edit)
