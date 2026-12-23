"""The reviewers' examples of the findings DESIGN.md 4.6 lists as open: undo combined with later edits."""

import os
import stat
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import rollback, run


def migrate(root: Path, *actions) -> None:
    for fn in actions:
        step = Step("t", "t", "root", lambda c: True, fn)
        run(discover(root), (Migration("a", "b", (step,)),), reporter=Reporter(), evidence=None)


def undo(root: Path, *, force: bool = False) -> None:
    assert rollback(discover(root), force=force, reporter=Reporter()) == ()


@pytest.mark.parametrize("below", ["", "box/"])
@pytest.mark.parametrize("mode", [0o700, 0o300])
def test_edit_below_an_unlistable_moved_directory_refuses_rollback(tmp_path, mode, below):
    # EG2-04-COMPOSE-REPLACE-SUBTREE: the directory between the written leaf and the root cannot be listed.
    require(tmp_path, "modes")
    (tmp_path / f"d/{below}nested").mkdir(parents=True)
    (tmp_path / f"d/{below}nested/datum").write_bytes(b"old")
    migrate(tmp_path, lambda c: c.home.write_bytes(f"d/{below}nested/datum", b"new"),
            lambda c: c.home.move("d", "e"))
    live = tmp_path / f"e/{below}nested/datum"
    saved = live.with_name("save.tmp")
    saved.write_bytes(b"new")
    saved.chmod(0o220)
    saved.replace(live)
    closed = tmp_path / "e" / below
    closed.chmod(mode)
    try:
        migrate(tmp_path, lambda c: c.home.write_bytes(f"e/{below}nested/other", b"x"))
        live.write_bytes(b"fix")
        ino = live.stat().st_ino
        with pytest.raises(ChangedPathError):
            rollback(discover(tmp_path), reporter=Reporter())
        assert (live.stat().st_ino, stat.S_IMODE(live.stat().st_mode)) == (ino, 0o220)
        assert "UNDO_INTENT" not in [r["type"] for r in InstallationJournal(tmp_path).records]
        live.chmod(0o600)
        assert live.read_bytes() == b"fix"
    finally:
        closed.chmod(0o700)


@pytest.mark.parametrize("directory", [False, True])
def test_moved_and_removed_name_is_relinked(tmp_path, directory):
    # DP9i: the alias is moved and removed before the first in-place write of the inode.
    require(tmp_path, "hardlinks")
    (tmp_path / "d").mkdir()
    file, alias = tmp_path / "file", tmp_path / ("d/link" if directory else "link")
    file.write_bytes(b"baseline")
    alias.hardlink_to(file)
    ino = file.stat().st_ino
    source, target, name = ("d", "e", "e/link") if directory else ("link", "relocated", "relocated")
    migrate(tmp_path, lambda c: c.home.move(source, target), lambda c: c.home.remove(name),
            lambda c: c.home.write_in_place("file", b"migrated"))
    undo(tmp_path)
    assert file.read_bytes() == alias.read_bytes() == b"baseline"
    assert file.stat().st_ino == alias.stat().st_ino == ino


def test_forced_rollback_never_writes_into_an_unrelated_hard_link(tmp_path):
    # DP9h: below a moved directory another program linked an unrelated file at a baseline name.
    require(tmp_path, "hardlinks")
    (tmp_path / "d").mkdir()
    (tmp_path / "d/item").write_bytes(b"baseline")
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"independent")
    migrate(tmp_path, lambda c: c.home.move("d", "e"))
    (tmp_path / "e/item").unlink()
    (tmp_path / "e/item").hardlink_to(unrelated)
    with pytest.raises(ChangedPathError):
        rollback(discover(tmp_path), reporter=Reporter())
    undo(tmp_path, force=True)
    assert (tmp_path / "d/item").read_bytes() == b"baseline"
    assert unrelated.read_bytes() == b"independent" and not unrelated.samefile(tmp_path / "d/item")


def test_in_place_write_does_not_lose_an_earlier_edit_beside_its_alias(tmp_path):
    # DP9g: the write refreshes the fingerprint of the directory that holds the edited sibling.
    require(tmp_path, "hardlinks")
    (tmp_path / "d").mkdir()
    (tmp_path / "file").write_bytes(b"baseline")
    (tmp_path / "d/link").hardlink_to(tmp_path / "file")
    (tmp_path / "d/sibling").write_bytes(b"original")
    migrate(tmp_path, lambda c: c.home.move("d", "e"))
    (tmp_path / "e/sibling").write_bytes(b"user edit")
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"migrated"))
    undo(tmp_path)
    assert (tmp_path / "d/sibling").read_bytes() == b"user edit"
    assert (tmp_path / "file").read_bytes() == b"baseline"


def test_moved_directory_survives_an_undo_repeated_after_its_rename(tmp_path, monkeypatch):
    # DP9f: the kept copy is not consumed before the inverse is acknowledged, so a repeated undo
    # never compares the restored directory with a partial copy.
    from hermes_upgrade.engine import recovery

    (tmp_path / "d").mkdir()
    for name in ("first", "second"):
        (tmp_path / "d" / name).write_bytes(name.encode())
    migrate(tmp_path, lambda c: c.home.move("d", "e"))
    inverse = recovery.inverse

    class Stop(BaseException):
        pass

    def interrupted(op, *args):
        inverse(op, *args)
        assert os.path.lexists(op["backup"])
        raise Stop

    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(recovery, "inverse", interrupted)
        rollback(discover(tmp_path), reporter=Reporter())
    from hermes_upgrade.engine.runner import recover

    recover(discover(tmp_path), reporter=Reporter())
    assert {p.name: p.read_bytes() for p in (tmp_path / "d").iterdir()} == {
        "first": b"first", "second": b"second"}
