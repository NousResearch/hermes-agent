import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back, supports
from test_datum_verification import apply_to

from hermes_upgrade.engine import recovery, txn
from hermes_upgrade.engine.api import Migration, Notice, Owed, ReadOnlyViewError, VerificationError
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import recover, rollback, run
from hermes_upgrade.lib import fsx


def test_entries_and_locations(tmp_path):
    p = tmp_path / "old"
    p.mkdir()
    (p / "data").touch()
    links = supports(tmp_path, "symlinks")
    if links:
        (p / "alias").symlink_to("data")
        (tmp_path / "dangling").symlink_to("absent")
        (tmp_path / "loop").symlink_to("loop")
    (tmp_path / "equal").touch()
    with readonly_views(discover(tmp_path)) as (h,):
        assert h.info("old/data").ino != h.info("equal").ino
        if links:
            assert h.info("dangling", follow_symlinks=False).link_target == "absent"
            assert h.info("dangling") is None
            with pytest.raises(ValueError, match="loop"):
                h.location("loop")
        for bad in ["../out", ".upgrade/lock"]:
            with pytest.raises(ValueError):
                h.location(bad)
        assert h.location() == str(tmp_path)
        with pytest.raises(ReadOnlyViewError):
            h.mkdir("x")
    assert not (tmp_path / ".upgrade").exists()

    def apply(c):
        h = c.home
        original = h.info("old/data")
        h.move("old", "new")
        name = "new/alias" if links else "new/data"
        assert h.info(name) == original
        assert h.location(name) == str(tmp_path / "new/data")
        h.writable(name)
        assert h.info("new/data").ino != original.ino
        assert h.location(name) == str(tmp_path / "new/data")
        h.create("implicit/file")
        assert h.info("implicit").kind == "dir" and h.info("implicit").ino is None

    apply_to(tmp_path, apply)


def test_hardlink_identity(tmp_path):
    require(tmp_path, "hardlinks")
    (tmp_path / "data").touch()
    (tmp_path / "hard").hardlink_to(tmp_path / "data")

    def apply(c):
        h = c.home
        assert h.info("hard").ino == h.info("data").ino
        h.remove("hard")
        assert h.info("hard") is None

    apply_to(tmp_path, apply)


def test_directory_create(tmp_path):
    def apply(c):
        h = c.home
        h.mkdir("parents/empty", mode=0o750)
        h.mkdir("parents/empty", exist_ok=True)
        with pytest.raises(FileExistsError):
            h.mkdir("parents/empty")
        assert h.is_dir("parents/empty") and list(h.iterdir("parents/empty")) == []
        h.create("parents/empty/payload")
        h.move("parents/empty", "moved")
        assert list(h.iterdir("moved")) == ["moved/payload"]
        h.remove("moved/payload")

    apply_to(tmp_path, apply)
    assert (tmp_path / "moved").is_dir()
    (tmp_path / "moved/unexpected").touch()
    with pytest.raises(ChangedPathError):
        rollback(discover(tmp_path), reporter=Reporter())
    (tmp_path / "moved/unexpected").unlink()
    rollback(discover(tmp_path), reporter=Reporter())
    assert not (tmp_path / "moved").exists() and not (tmp_path / "parents").exists()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_text_copy(tmp_path, encoding, newline):
    src = tmp_path / "src"
    src.write_bytes("\ufeffbad\r\njson\rx".encode())

    def copy(c):
        c.home.copy_text("src", "dst.json", encoding=encoding, newline=newline)

    apply_to(tmp_path, copy)
    assert (tmp_path / "dst.json").read_bytes() == (
        ("\ufeff" if encoding == "utf-8" else "") + newline.join(["bad", "json", "x"])
    ).encode()
    with rolled_back(FileExistsError):
        apply_to(tmp_path, copy)
    rollback(discover(tmp_path), reporter=Reporter())
    for name in ["src", "dst.json"]:

        def edit(c, name=name):
            copy(c)
            c.home.writable(name).write_bytes(b"changed")

        with rolled_back(VerificationError):
            apply_to(tmp_path, edit)
    src.write_bytes(b"\xff")
    with rolled_back(UnicodeDecodeError):
        apply_to(tmp_path, copy)


def test_notice_rows(tmp_path):
    def rows(c):
        with pytest.raises(ReadOnlyViewError):
            c.owe("ignored", "ignored")
        yield "row", c.root.id
        yield "row", c.root.id

    result = run(
        discover(tmp_path),
        [Migration("a", "b", notices=(Notice("n", "root", entries=rows),))],
        reporter=Reporter(),
        evidence=None,
    )
    assert result.owed == (Owed("a__b", "root", "row", "root"),)
    with pytest.raises(ValueError):
        run(
            discover(tmp_path),
            [Migration("b", "c", notices=(Notice("invalid", "root"),))],
            reporter=Reporter(),
            evidence=None,
        )


def test_mode_only_drift(tmp_path):
    require(tmp_path, 'modes')
    p = tmp_path / ".env"
    p.touch(mode=0o644)
    apply_to(tmp_path, lambda c: c.home.writable(".env").chmod(0o600))
    assert p.stat().st_mode & 0o777 == 0o600
    p.chmod(0o644)
    with pytest.raises(ChangedPathError):
        rollback(discover(tmp_path), reporter=Reporter())


def test_fk_same_row_same_parent(tmp_path):
    with closing(sqlite3.connect(tmp_path / "db", autocommit=True)) as db:
        db.executescript(
            "create table p(id primary key); create table c(a references p,b references p(id));"
            "insert into c values(1,null)"
        )

    def reorder(c):
        c.home.store("db").executescript(
            "alter table c rename to old; "
            "create table c(a,b,foreign key(b) references p, foreign key(a) references p(id)); "
            "insert into c select * from old; drop table old"
        )

    apply_to(tmp_path, reorder)
    with rolled_back(VerificationError):
        apply_to(tmp_path, lambda c: c.home.store("db").execute("update c set b=2"))


def test_insecure_workspace(tmp_path):
    require(tmp_path, 'modes')
    work = tmp_path / ".upgrade"
    work.mkdir()
    work.chmod(0o755)
    with pytest.raises(PermissionError, match="private"):
        apply_to(tmp_path, lambda c: c.home.create("file"))
    assert not list(work.iterdir())


def bundle(c):
    staged = c.home.writable(".env")
    staged.write_bytes(b"updated")
    modes = supports(staged.parent, "modes")
    if modes:
        staged.chmod(0o600)
    c.home.mkdir("implicit/empty", mode=0o750)
    c.home.copy_text("src", "implicit/empty/bad.json", encoding="utf-8-sig", newline="\n")
    db = c.home.store("cron/executions.db")
    assert db.execute("pragma journal_mode=wal").fetchone() == ("wal",)
    db.executescript("pragma user_version=9; create table executions(id integer primary key);")
    c.home.chmod("cron/executions.db", 0o640)
    if modes:
        c.home.chmod("src", 0o600)
        c.home.chmod("", 0o750)
    else:
        # Windows chmod is a no-op. Keep seven real interruption points in
        # both directions, including the last two operations of the bundle.
        c.home.create("first").write_bytes(b"first")
        c.home.create("last").write_bytes(b"last")
    c.owe("row", "first add 7")


def seed(root):
    (root / ".env").write_bytes(b"sensitive-data")
    (root / "src").write_bytes(b"bad\r\n")
    if supports(root, 'modes'):
        (root / ".env").chmod(0o644)
        root.chmod(0o700)
        (root / "src").chmod(0o644)


def invoke_crash(root, command, cut, when):
    result = subprocess.run(
        [sys.executable, __file__, root, command, str(cut), when], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 70, result.stderr


def assert_restored(root):
    assert (root / '.env').read_bytes() == b'sensitive-data'
    assert (root / 'src').read_bytes() == b'bad\r\n'
    assert not any((root / n).exists() for n in ('implicit', 'cron', 'first', 'last'))
    if supports(root, 'modes'):
        assert (root / '.env').stat().st_mode & 0o777 == 0o644
        assert root.stat().st_mode & 0o777 == 0o700
        assert (root / 'src').stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("undo", [False, True])
@pytest.mark.parametrize("cut", range(7))  # five renames and two chmods (two creates without modes)
@pytest.mark.parametrize("when", ["before", "after"])
def test_rename_boundaries(tmp_path, undo, cut, when):
    seed(tmp_path)
    installation = discover(tmp_path)
    if undo:
        apply_to(tmp_path, bundle)
    invoke_crash(tmp_path, "undo" if undo else "commit", cut, when)
    reporter = Reporter()
    result = recover(installation, reporter=reporter)
    if not undo:
        assert (tmp_path / '.env').read_bytes() == b'updated'
        assert (tmp_path / "implicit/empty/bad.json").read_bytes() == b"bad\n"
        store = tmp_path / "cron/executions.db"
        assert list(store.parent.iterdir()) == [store]
        if supports(tmp_path, 'modes'):
            assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600
            assert (tmp_path / "implicit/empty").stat().st_mode & 0o777 == 0o750
            assert tmp_path.stat().st_mode & 0o777 == 0o750
            assert (tmp_path / "src").stat().st_mode & 0o777 == 0o600
            assert store.stat().st_mode & 0o777 == 0o640
        else:
            assert (tmp_path / 'first').read_bytes() == b'first'
            assert (tmp_path / 'last').read_bytes() == b'last'
        assert store.read_bytes()[18:20] == b"\x02\x02"  # WAL read and write versions
        with closing(sqlite3.connect(store.as_uri() + "?immutable=1", uri=True)) as db:
            assert db.execute("pragma user_version").fetchone() == (9,)
            assert db.execute("select id from executions").fetchall() == []
        assert result.owed == (Owed("0.22.0__0.22.2", "root", "row", "first add 7"),)
        assert reporter.events[-1][1][-1] == result.owed
        rollback(installation, reporter=Reporter())
    else:
        assert result.owed == ()
    assert_restored(tmp_path)
    assert b"sensitive-data" not in (tmp_path / ".upgrade/journal.jsonl").read_bytes()


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("cut", [5, 6])
def test_abandon_final_operations(tmp_path, when, cut):
    seed(tmp_path)
    invoke_crash(tmp_path, "commit", cut, when)
    recover(discover(tmp_path), rollback=True, reporter=Reporter())
    assert_restored(tmp_path)


def test_replay_rejects_staged_drift(tmp_path):
    seed(tmp_path)
    invoke_crash(tmp_path, "commit", 0, "before")
    op = InstallationJournal(tmp_path).records[-1]["data"]["operations"][0]
    if supports(tmp_path, 'modes'):
        Path(op["stage"]).chmod(0o644)
    else:
        Path(op["stage"]).write_bytes(b'tampered')
    with pytest.raises(txn.UpgradeError, match="staged content changed"):
        recover(discover(tmp_path), reporter=Reporter())


@pytest.mark.parametrize("abandon", [False, True])
def test_owed_on_resume(tmp_path, abandon):
    seed(tmp_path)
    invoke_crash(tmp_path, "commit", 0, "after")
    inst = discover(tmp_path)
    reporter = Reporter()
    if abandon:
        assert recover(inst, rollback=True, reporter=reporter).owed == ()
    result = run(inst, (), evidence=None, reporter=reporter)
    assert result.owed == (() if abandon else (Owed("0.22.0__0.22.2", "root", "row", "first add 7"),))
    assert reporter.events[-1][1][-1] == result.owed
    assert run(inst, (), evidence=None, reporter=Reporter()).owed == ()


def test_legacy_intent(tmp_path):
    j = InstallationJournal(tmp_path)
    j.append("old", "TXN_BEGIN", {"source": "a", "target": "b"})
    j.append("old", "COMMIT_INTENT", {"operations": []})
    assert recover(discover(tmp_path), reporter=Reporter()).owed is None


def test_copy_is_private_on_open(tmp_path, monkeypatch):
    src = tmp_path / "secret"
    src.touch(mode=0o600)
    src.write_bytes(b"private")
    dst = tmp_path / "copy"
    seen = []
    real = os.open

    def opening(path, flags, *args, **kwargs):
        fd = real(path, flags, *args, **kwargs)
        if path == dst:
            seen.append(os.fstat(fd).st_mode & 0o777)
        return fd

    monkeypatch.setattr(os, "open", opening)
    old = os.umask(0)
    try:
        fsx.copy_file(src, dst)
    finally:
        os.umask(old)
    assert dst.read_bytes() == src.read_bytes()
    if supports(tmp_path, 'modes'):
        assert seen == [0o600]


@pytest.mark.parametrize("slot", ["stage", "backup", "probe", "external"])
def test_workspace_ancestors(tmp_path, slot):
    require(tmp_path, 'modes')
    if slot == 'external':
        require(tmp_path, 'symlinks')
    root = tmp_path / "home"
    root.mkdir()
    if slot in ("stage", "backup", "external"):
        seed(root)
        if slot == "external":
            (root / ".env").rename(tmp_path / "external")
            (root / ".env").symlink_to(tmp_path / "external")
        invoke_crash(root, "commit", 0, "after")
        op = InstallationJournal(root).records[-1]["data"]["operations"][0]
        broad = Path(op["base"] if slot == "external" else op[slot]).parent
        if slot == "external":
            broad = Path(op["base"])
    else:
        broad = root / ".upgrade/probe"
        broad.parent.mkdir(mode=0o700)
        broad.mkdir(mode=0o700)
    broad.chmod(0o755)
    with pytest.raises(PermissionError, match="private"):
        recover(discover(root), reporter=Reporter())
    assert broad.stat().st_mode & 0o777 == 0o755


def test_readonly_location_and_denials(tmp_path):
    links = supports(tmp_path, 'symlinks')
    modes = supports(tmp_path, 'modes')
    root = tmp_path / "old"
    home = root / "profiles/p"
    home.mkdir(parents=True)
    if links:
        (root / "current").symlink_to(Path("profiles/p"), target_is_directory=True)
        (home / "outside").symlink_to(tmp_path / "external", target_is_directory=True)
    renamed = tmp_path / "new"
    root.rename(renamed)
    with readonly_views(discover(renamed)) as (h, profile):
        assert h.location("profiles/p") == profile.location() == str(renamed / "profiles/p")
        if links:
            assert h.location("current") == profile.location()
            assert profile.location("outside/absent") == str(tmp_path / "external/absent")
        info = profile.info()
        if modes:
            assert info.uid == os.geteuid() and info.owned_by_effective_user is True
        if modes and os.geteuid() != 0:
            inaccessible = renamed / "profiles/p"
            inaccessible.chmod(0)
            try:
                with pytest.raises(PermissionError):
                    profile.info("absent")
            finally:
                inaccessible.chmod(0o700)
    assert not (renamed / ".upgrade").exists()


def test_mkdir_collisions(tmp_path):
    (tmp_path / "file").touch()
    names = ['file']
    if supports(tmp_path, 'symlinks'):
        (tmp_path / "link").symlink_to("absent")
        names.append('link')

    def apply(c):
        for name in names:
            with pytest.raises(FileExistsError):
                c.home.mkdir(name, exist_ok=True)
        with pytest.raises(NotADirectoryError):
            c.home.mkdir("file/child")
        c.home.mkdir("only")

    apply_to(tmp_path, apply)
    assert list((tmp_path / "only").iterdir()) == [] and not (tmp_path / "absent").exists()


def test_text_verification_rederives_bytes(tmp_path):
    (tmp_path / "src").write_bytes(b"bad\r")

    def tamper(c):
        c.home.copy_text("src", "dst.json", encoding="utf-8", newline="\n")
        # Simulate stage damage, not a lawful request for a writable destination.
        next((tmp_path / ".upgrade").glob("txn-*/stage/**/dst.json")).write_bytes(b"{}")

    with rolled_back(VerificationError, match="text transfer differs"):
        apply_to(tmp_path, tamper)
    assert not (tmp_path / "dst.json").exists()


def test_notice_after_level_skip_and_preintent_abandon(tmp_path):
    (tmp_path / "profiles/p").mkdir(parents=True)

    def rows(c):
        assert c.evidence.later_than(c.home.id, "db", c.target)
        if c.home is not c.root and c.root.info("profiles/p") is not None:
            yield "owner", "ambiguous row 7"

    class Evidence:
        def path_admissible(self, home, path):
            return True

        def later_than(self, home, datum, target):
            return True

    step = txn.Step("s", "s", "each-home", lambda c: pytest.fail("not needed"), lambda c: None, datum="db")
    migration = Migration("a", "b", (step,), notices=(Notice("n", "each-home", entries=rows),))
    got = run(discover(tmp_path), [migration], reporter=Reporter(), evidence=Evidence())
    assert got.owed == (Owed("a__b", "profile:p", "owner", "ambiguous row 7"),)
    j = InstallationJournal(tmp_path)
    j.append("aborted", "TXN_BEGIN", {"source": "b", "target": "c"})
    assert recover(discover(tmp_path), reporter=Reporter()).owed == ()


def test_legacy_directory_image(tmp_path):
    p = tmp_path / "tree"
    p.mkdir()
    child = p / "file"
    child.write_bytes(b"payload")
    old = txn.stamp(p, modes=False)
    assert txn.matches(p, old)
    child.chmod(0o600)
    assert txn.matches(p, old)
    child.write_bytes(b"changed")
    assert not txn.matches(p, old)


if __name__ == "__main__":
    root, command, cut, when = sys.argv[1:]
    module = txn if command == "commit" else recovery
    rename = module.replace
    calls = 0

    def interrupt(a, b):
        global calls
        if calls == int(cut) and when == "before":
            os._exit(70)
        if isinstance(b, int):
            fsx.chmod_durable(a, b)
        else:
            rename(a, b)
        if calls == int(cut) and when == "after":
            os._exit(70)
        calls += 1

    module.replace = interrupt
    module.chmod_durable = interrupt
    if command == "commit":
        apply_to(Path(root), bundle)
    else:
        rollback(discover(Path(root)), reporter=Reporter())
