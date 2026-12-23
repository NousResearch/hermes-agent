"""``HomeView.write_in_place`` (owner ruling DP9 = A): the commit writes the existing inode.

Contract: the original bytes and mode are saved in the transaction's backup slot before the first
write; the write goes to the same inode (no rename), so a read-only directory does not stop it and
every hard link sees the new bytes; rollback and recovery write the saved bytes back into the same
inode and are idempotent; an interrupted write is recoverable from the backup.
"""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, supports
from test_datum_verification import apply_to, migration

from hermes_upgrade.engine import recovery, txn
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, finalize, recover, rollback, run

OLD = b"old bytes\n" * 64
NEW = b"new bytes, longer than the old ones\n" * 128


def unprivileged() -> None:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("POSIX permission bits do not restrict this account")


def seed(root: Path, *, link: bool = False) -> tuple[Path, Path | None]:
    f = root / "d" / "f"
    f.parent.mkdir()
    f.write_bytes(OLD)
    if supports(root, "modes"):
        f.chmod(0o640)
    other = None
    if link:
        if not supports(root, "hardlinks"):
            pytest.skip("hard links are not available here")
        other = root / "other"
        os.link(f, other)
    return f, other


def rewrite(c) -> None:
    c.home.write_in_place("d/f", NEW)
    assert c.home.read_bytes("d/f") == NEW  # read-your-writes


def assert_old(f: Path, other: Path | None, ino: int) -> None:
    assert f.read_bytes() == OLD and f.stat().st_ino == ino
    if other is not None:
        assert other.read_bytes() == OLD and f.samefile(other)
    if supports(f.parent.parent, "modes"):
        assert stat.S_IMODE(f.stat().st_mode) == 0o640


def assert_new(f: Path, other: Path | None, ino: int) -> None:
    assert f.read_bytes() == NEW and f.stat().st_ino == ino
    if other is not None:
        assert other.read_bytes() == NEW and f.samefile(other)
    if supports(f.parent.parent, "modes"):
        assert stat.S_IMODE(f.stat().st_mode) == 0o640


def test_in_place_write_keeps_the_inode_and_rolls_back(tmp_path):
    f, other = seed(tmp_path, link=supports(tmp_path, "hardlinks"))
    ino = f.stat().st_ino
    apply_to(tmp_path, rewrite)
    assert_new(f, other, ino)
    rollback(discover(tmp_path), reporter=Reporter())
    assert_old(f, other, ino)


def test_in_place_write_under_a_read_only_directory(tmp_path):
    unprivileged()
    f, other = seed(tmp_path, link=True)
    ino = f.stat().st_ino
    f.parent.chmod(0o555)
    try:
        apply_to(tmp_path, rewrite)
        assert_new(f, other, ino)
        rollback(discover(tmp_path), reporter=Reporter())
        assert_old(f, other, ino)
    finally:
        f.parent.chmod(0o700)


def test_replacement_stays_the_default(tmp_path):
    f, other = seed(tmp_path, link=True)
    ino = f.stat().st_ino
    apply_to(tmp_path, lambda c: c.home.write_bytes("d/f", NEW))
    assert f.read_bytes() == NEW and f.stat().st_ino != ino
    assert other is not None and other.read_bytes() == OLD  # a replacement splits the names


def test_unchanged_in_place_write_is_dropped(tmp_path):
    f, _ = seed(tmp_path)
    before = f.stat()
    apply_to(tmp_path, lambda c: c.home.write_in_place("d/f", OLD))
    after = f.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_in_place_write_through_a_link_writes_its_target(tmp_path):
    f, _ = seed(tmp_path)
    if not supports(tmp_path, "symlinks"):
        pytest.skip("symbolic links are not available to this account")
    (tmp_path / "alias").symlink_to(Path("d") / "f")
    ino = f.stat().st_ino
    apply_to(tmp_path, lambda c: c.home.write_in_place("alias", NEW))
    assert (tmp_path / "alias").is_symlink()
    assert_new(f, None, ino)


def test_mixing_in_place_and_replacement_is_refused(tmp_path):
    seed(tmp_path)

    def apply(c):
        c.home.write_in_place("d/f", NEW)
        c.home.write_bytes("d/f", OLD)

    with pytest.raises(MigrationRolledBackError, match="both in place and by replacement"):
        apply_to(tmp_path, apply)


def test_in_place_write_needs_an_existing_file(tmp_path):
    (tmp_path / "d").mkdir()
    with pytest.raises(MigrationRolledBackError):
        apply_to(tmp_path, lambda c: c.home.write_in_place("d/missing", NEW))


def test_two_migrations_keep_the_first_pre_image(tmp_path):
    f, other = seed(tmp_path, link=supports(tmp_path, "hardlinks"))
    ino = f.stat().st_ino
    first = migration(lambda c: c.home.write_in_place("d/f", NEW))
    second = Migration("0.22.2", "0.22.3", (Step("t", "t", "root", lambda c: True,
                                                 lambda c: c.home.write_in_place("d/f", NEW + b"more")),))
    run(discover(tmp_path), [first, second], reporter=Reporter(), evidence=None)
    assert f.read_bytes() == NEW + b"more" and f.stat().st_ino == ino
    rollback(discover(tmp_path), reporter=Reporter())
    assert_old(f, other, ino)
    finalize(discover(tmp_path))
    assert_old(f, other, ino)


# Commit cuts: before the intent (verification), after the intent before the backup, after the backup
# before the write, in the middle of the write, after the write before its acknowledgement.
CUTS = ["before-intent", "before-backup", "after-backup", "mid-write", "op-hook"]


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("then", ["recover", "recover-rollback"])
def test_commit_crash_cuts(tmp_path, cut, then):
    f, other = seed(tmp_path, link=supports(tmp_path, "hardlinks"))
    ino = f.stat().st_ino
    crash(tmp_path, "commit", cut)
    if cut == "mid-write":
        assert f.read_bytes() == NEW[: len(NEW) // 2]  # the cut really interrupted a write
    installation = discover(tmp_path)
    outcome = recover(installation, rollback=then == "recover-rollback", reporter=Reporter())
    assert outcome is not None
    if cut == "before-intent" or then == "recover-rollback":
        assert outcome.outcome == "rolled-back"
        assert_old(f, other, ino)
        return
    assert outcome.outcome == "completed"
    assert_new(f, other, ino)
    rollback(installation, reporter=Reporter())
    assert_old(f, other, ino)


@pytest.mark.parametrize("cut", ["mid-restore", "after-restore"])
def test_undo_crash_cuts(tmp_path, cut):
    f, other = seed(tmp_path, link=supports(tmp_path, "hardlinks"))
    ino = f.stat().st_ino
    apply_to(tmp_path, rewrite)
    crash(tmp_path, "undo", cut)
    assert recover(discover(tmp_path), reporter=Reporter()) is not None
    assert_old(f, other, ino)
    assert recover(discover(tmp_path), reporter=Reporter()) is None


def crash(root: Path, command: str, cut: str) -> None:
    env = {**os.environ}
    if cut == "op-hook":
        env["HERMES_UPGRADE_CRASH_IN_OP"] = "0"
    result = subprocess.run([sys.executable, __file__, str(root), command, cut], capture_output=True,
                            text=True, timeout=60, env=env)
    assert result.returncode == 70, result.stderr


if __name__ == "__main__":
    root, command, cut = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    real_verify, real_save, real_write = txn.verify, txn.save_inplace, txn.write_into

    def verify(overlay):
        real_verify(overlay)
        if cut == "before-intent":
            os._exit(70)

    def save(path, backup):
        if cut == "before-backup":
            os._exit(70)
        real_save(path, backup)
        if cut == "after-backup":
            os._exit(70)

    def half(path, source):
        data = source.read_bytes()
        with open(path, "r+b") as out:  # noqa: PTH123 -- the same inode, as write_into opens it
            out.truncate(0)
            out.write(data[: len(data) // 2])
            out.flush()
            os.fsync(out.fileno())
        os._exit(70)

    def restore(path, source):
        if cut == "mid-restore":
            half(path, source)
        real_write(path, source)
        if cut == "after-restore":
            os._exit(70)

    txn.verify, txn.save_inplace = verify, save
    if cut == "mid-write":
        txn.write_into = half
    recovery.write_into = restore
    if command == "commit":
        apply_to(root, rewrite)
    else:
        rollback(discover(root), reporter=Reporter())
    sys.exit(3)  # the cut was never reached
