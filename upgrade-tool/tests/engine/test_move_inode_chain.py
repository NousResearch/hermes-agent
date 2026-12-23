"""MOVE and in-place writes compose by inode identity (fifth desktop fix round, DP9d/DP9e;
review-desktop-fix4/REVIEW.md; coordinator ruling: the undo chain is keyed by INODE identity).

- DP9d: a MOVE that keeps a copy of a baseline regular file journals that file's identity
  ``[dev, ino]``. Its undo renames THAT inode back whenever it is still present (the kept copy only
  supplies the bytes, and is the entry itself only when the inode is gone). An in-place pre-image is
  pruned by identity (an earlier in-place write of the same inode already holds the first image),
  never because a MOVE copy "covers" its path: the copy holds bytes, not the inode.
- DP9e: an in-place write changes every name of its inode, so the committed fingerprint of every
  watched directory that contains one of those names is refreshed too.

Every case ends with every name on the original inode holding the baseline bytes.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, supports

from hermes_upgrade.engine import recovery
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import recover, rollback, run

EDGES = [("0.22.0", "0.22.1"), ("0.22.1", "0.22.2"), ("0.22.2", "0.22.3"), ("0.22.3", "0.22.4")]


def migrate(root: Path, *applies) -> None:
    migrations = [Migration(a, b, (Step(f"s{i}", "s", "root", lambda c: True, apply),))
                  for i, ((a, b), apply) in enumerate(zip(EDGES, applies, strict=False))]
    run(discover(root), migrations, reporter=Reporter(), evidence=None)


def records(root: Path, kind: str) -> list[dict]:
    lines = (root / ".upgrade" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    return [r["data"] for r in map(json.loads, lines) if r["type"] == kind]


def operations(root: Path) -> list[dict]:
    return [op for d in records(root, "COMMIT_INTENT") for op in d["operations"]]


def pruned(root: Path) -> set[str]:
    return {d["backup"] for d in records(root, "BACKUP_PRUNED")}


def linked(root: Path, name: str = "file", alias: str = "link", data: bytes = b"baseline") -> int:
    if not supports(root, "hardlinks"):
        pytest.skip("hard links are not available here")
    for p in (root / name, root / alias):
        p.parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(data)
    os.link(root / name, root / alias)
    return (root / name).stat().st_ino


def same(a: Path, b: Path, ino: int, data: bytes = b"baseline") -> None:
    assert (a.read_bytes(), b.read_bytes()) == (data, data)
    assert a.samefile(b) and a.stat().st_ino == ino


def undo(root: Path, *, force: bool = False) -> None:
    assert rollback(discover(root), force=force, reporter=Reporter()) == ()


# --- DP9d: MOVE undo renames the moved inode back; in-place pre-images are kept by identity ---


def move_then_write(c):
    c.home.move("file", "relocated")


def write_relocated(c):
    c.home.write_in_place("relocated", b"first")


def test_move_then_in_place_write_of_the_destination(tmp_path):
    # Reviewer ordering 1 (move-first-then-inplace).
    ino = linked(tmp_path)
    migrate(tmp_path, move_then_write, write_relocated)
    move, write = operations(tmp_path)
    assert move["kind"] == "MOVE" and move["keep_move"]
    assert move["identity"] == [(tmp_path / "relocated").stat().st_dev, ino]
    assert write["inplace"] and write["backup"] not in pruned(tmp_path)  # not covered by the copy
    assert (tmp_path / "link").read_bytes() == b"first"
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "link", ino)
    assert not (tmp_path / "relocated").exists()


def test_in_place_write_then_move_of_the_alias_then_another_write(tmp_path):
    # Reviewer ordering 2 (inplace-move-alias-inplace).
    ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"),
            lambda c: c.home.move("link", "relocated"), lambda c: c.home.write_bytes("file", b"second"))
    first, move, second = operations(tmp_path)
    assert move["keep_move"] and move["identity"][1] == ino
    assert second["inplace"] and second["identity"] == first["identity"]
    # The first image of the inode is the one retained (pruned by identity, not by path).
    assert first["backup"] not in pruned(tmp_path) and second["backup"] in pruned(tmp_path)
    same(tmp_path / "file", tmp_path / "relocated", ino, b"second")
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "link", ino)
    assert not (tmp_path / "relocated").exists()


def test_in_place_write_then_move_of_the_alias_control(tmp_path):
    # The reviewer's control (move-alias-without-later-write): already passing, kept passing.
    ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"),
            lambda c: c.home.move("link", "relocated"))
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "link", ino)


def test_move_then_in_place_write_through_the_other_name(tmp_path):
    ino = linked(tmp_path)
    migrate(tmp_path, move_then_write, lambda c: c.home.write_in_place("link", b"first"))
    same(tmp_path / "relocated", tmp_path / "link", ino, b"first")
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "link", ino)


def test_move_and_in_place_write_in_one_transaction(tmp_path):
    ino = linked(tmp_path)

    def both(c):
        c.home.move("file", "relocated")
        c.home.write_in_place("relocated", b"first")

    migrate(tmp_path, both)
    assert not pruned(tmp_path)
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "link", ino)


def test_move_then_two_in_place_writes(tmp_path):
    ino = linked(tmp_path)
    migrate(tmp_path, move_then_write, write_relocated, lambda c: c.home.write_bytes("link", b"second"))
    _, first, second = operations(tmp_path)
    assert first["backup"] not in pruned(tmp_path) and second["backup"] in pruned(tmp_path)
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "link", ino)


@pytest.mark.parametrize("name", ["file", "e/link"])
def test_in_place_directory_move_then_another_in_place_write(tmp_path, name):
    # The later write's image is pruned by identity (the first image is retained); the directory's
    # undo renames the tree back and writes its kept bytes into the same inode.
    ino = linked(tmp_path, "file", "d/link")
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"), lambda c: c.home.move("d", "e"),
            lambda c: c.home.write_bytes(name, b"second"))
    same(tmp_path / "file", tmp_path / "e" / "link", ino, b"second")
    first, move, second = operations(tmp_path)
    assert move["identity"] == [(tmp_path / "e").stat().st_dev, (tmp_path / "e").stat().st_ino]
    assert first["backup"] not in pruned(tmp_path) and second["backup"] in pruned(tmp_path)
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "d" / "link", ino)


DIRECTORY_CHAINS = {
    # A pruned pre-image inside a moved directory: the tree no longer matches its kept copy, so the
    # copy restores only what no longer exists; every inode still there is renamed back with it.
    "remove-inside": (lambda c: c.home.write_in_place("file", b"first"), lambda c: c.home.move("d", "g"),
                      lambda c: c.home.remove("g/other")),
    "replace-inside": (lambda c: c.home.write_in_place("d/link", b"first"), lambda c: c.home.move("d", "e"),
                       lambda c: c.home.write_bytes("e/other", b"new")),
    "write-alias-then-replace": (lambda c: c.home.move("d", "e"),
                                 lambda c: c.home.write_bytes("e/other", b"new"),
                                 lambda c: c.home.write_in_place("e/link", b"first")),
    "moved-twice": (lambda c: c.home.write_in_place("file", b"first"), lambda c: c.home.move("d", "e"),
                    lambda c: (c.home.remove("e/other"), c.home.write_in_place("e/link", b"second")),
                    lambda c: c.home.move("e", "g")),
    "no-in-place": (lambda c: c.home.move("d", "e"), lambda c: c.home.remove("e/other")),
}


@pytest.mark.parametrize("chain", sorted(DIRECTORY_CHAINS))
def test_directory_move_with_structural_edits_inside(tmp_path, chain):
    ino = linked(tmp_path, "file", "d/link")
    (tmp_path / "d" / "other").write_bytes(b"other")
    migrate(tmp_path, *DIRECTORY_CHAINS[chain])
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "d" / "link", ino)
    assert (tmp_path / "d" / "other").read_bytes() == b"other"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != ".upgrade") == ["d", "file"]


def test_directory_move_then_in_place_write_inside(tmp_path):
    # The kept copy of a moved directory also holds bytes only: the in-place pre-image of a file
    # inside it is kept, and the tree (now matching its copy again) is renamed back.
    ino = linked(tmp_path, "d/file", "link")
    migrate(tmp_path, lambda c: c.home.move("d", "e"), lambda c: c.home.write_in_place("e/file", b"first"))
    assert not pruned(tmp_path)
    undo(tmp_path)
    same(tmp_path / "d" / "file", tmp_path / "link", ino)
    assert not (tmp_path / "e").exists()


def test_forced_undo_renames_the_inode_back_and_restores_its_bytes(tmp_path):
    # Someone edits the moved inode after the commit: forced undo still returns THAT inode, with the
    # kept copy's bytes, instead of a detached copy.
    ino = linked(tmp_path)
    migrate(tmp_path, move_then_write)
    with (tmp_path / "relocated").open("r+b") as f:
        f.write(b"EDITED")
    with pytest.raises(ChangedPathError):
        undo(tmp_path)
    undo(tmp_path, force=True)
    same(tmp_path / "file", tmp_path / "link", ino)


def test_moved_inode_gone_falls_back_to_the_kept_copy(tmp_path):
    # The copy is the fallback for an entry that no longer exists (forced undo after a deletion).
    linked(tmp_path)
    migrate(tmp_path, move_then_write)
    (tmp_path / "relocated").unlink()
    undo(tmp_path, force=True)
    assert (tmp_path / "file").read_bytes() == b"baseline"
    assert not (tmp_path / "relocated").exists()


def test_a_replaced_destination_still_rolls_back_from_the_copy(tmp_path):
    # An ordinary (renaming) write of a moved unlinked file keeps its own pre-image: the MOVE undo
    # renames the entry itself back (L-1), and the copy is only its fallback.
    (tmp_path / "file").write_bytes(b"baseline")
    migrate(tmp_path, move_then_write, lambda c: c.home.write_bytes("relocated", b"new"))
    _, write = operations(tmp_path)
    assert not write.get("inplace") and write["backup"] not in pruned(tmp_path)
    undo(tmp_path)
    assert (tmp_path / "file").read_bytes() == b"baseline" and not (tmp_path / "relocated").exists()


def test_legacy_move_without_identity_uses_the_fingerprint():
    op = {"kind": "MOVE", "keep_move": True}
    assert recovery.moved_inode(op) is None
    assert recovery.moved_inode(dict(op, identity=[3, 4])) == (3, 4)


# --- DP9e: watched directories holding another name of an in-place inode are refreshed ---


def nested(root: Path) -> int:
    ino = linked(root, "file", "d/link")
    (root / "d" / "other").write_bytes(b"other")
    migrate(root, lambda c: c.home.move("d", "e"), lambda c: c.home.write_in_place("file", b"first"))
    same(root / "file", root / "e" / "link", ino, b"first")
    return ino


def test_in_place_write_through_a_name_outside_a_watched_directory(tmp_path):
    # The reviewer's witness (alias-under-watched-directory): immediate rollback succeeds.
    ino = nested(tmp_path)
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "d" / "link", ino)
    assert not (tmp_path / "e").exists()


@pytest.mark.parametrize("edit", ["other", "link", "added"])
def test_later_edit_under_the_refreshed_directory_is_refused(tmp_path, edit):
    nested(tmp_path)
    target = tmp_path / "e" / edit
    if edit == "added":
        target.write_bytes(b"new")
    else:
        with target.open("r+b") as f:
            f.write(b"X")
    expected = target.read_bytes()
    with pytest.raises(ChangedPathError):
        undo(tmp_path)
    assert target.read_bytes() == expected  # nothing was undone
    assert not records(tmp_path, "UNDO_INTENT")


def test_deeper_watched_directory_is_refreshed(tmp_path):
    ino = linked(tmp_path, "file", "d/sub/link")
    migrate(tmp_path, lambda c: c.home.move("d", "e"), lambda c: c.home.write_in_place("file", b"first"))
    undo(tmp_path)
    same(tmp_path / "file", tmp_path / "d" / "sub" / "link", ino)


# --- interrupted undo: the renamed-back inode survives every cut ---


@pytest.mark.parametrize(("chain", "cut"), [
    (chain, cut) for chain in ("move-write", "write-move-write")
    for cut in ("after-rename-back", "mid-rewrite", "after-restore")
])
def test_interrupted_undo(tmp_path, chain, cut):
    ino = linked(tmp_path)
    if chain == "move-write":
        migrate(tmp_path, move_then_write, write_relocated)
    else:
        migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"),
                lambda c: c.home.move("link", "relocated"), lambda c: c.home.write_bytes("file", b"second"))
    result = subprocess.run([sys.executable, __file__, str(tmp_path), cut], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 70, result.stderr
    recover(discover(tmp_path), reporter=Reporter())
    same(tmp_path / "file", tmp_path / "link", ino)
    assert not (tmp_path / "relocated").exists()
    assert recover(discover(tmp_path), reporter=Reporter()) is None


if __name__ == "__main__":
    root, cut = Path(sys.argv[1]), sys.argv[2]
    real_replace, real_write = recovery.replace, recovery.write_into

    def rename(source, dest):
        real_replace(source, dest)
        if cut == "after-rename-back" and Path(source).name == "relocated":
            os._exit(70)

    def restore(path, source):
        data = Path(source).read_bytes()
        if cut == "mid-rewrite" and data == b"baseline":  # the in-place undo writes the first image back
            with open(path, "r+b") as out:  # noqa: PTH123 -- the same inode, as write_into opens it
                out.truncate(0)
                out.write(data[:2])
                out.flush()
                os.fsync(out.fileno())
            os._exit(70)
        real_write(path, source)
        if cut == "after-restore" and data == b"baseline":
            os._exit(70)

    recovery.replace, recovery.write_into = rename, restore
    rollback(discover(root), reporter=Reporter())
    sys.exit(3)  # the cut was never reached
