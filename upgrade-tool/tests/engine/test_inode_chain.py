"""The in-place undo chain is keyed by inode identity (fourth desktop fix round, DP9a-c;
review-desktop-fix3/REVIEW.md; owner ruling A carried).

An in-place write records the identity ``[dev, ino]`` of the file it writes. Its undo writes the saved
bytes back into THAT inode, so:

- DP9a: a later DELETE (or a removal after a MOVE) whose backup holds a name of that inode is kept,
  never pruned as "path already covered", until the in-place undo has run; rollback re-links the names
  and restores the bytes into the original inode.
- DP9b: only the journaled identity promotes a later write to in place; an unrelated inode that later
  stands at the same path is replaced as usual (live-path inference is for journals without identity).
- DP9c: within one transaction every name of an inode written in place shares ONE stage (last write
  wins for every name), used for publication, the committed fingerprints and recovery.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, supports

from hermes_upgrade.engine import recovery, txn
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import RESOLVES_LINKS, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, rollback, run

EDGES = [("0.22.0", "0.22.1"), ("0.22.1", "0.22.2"), ("0.22.2", "0.22.3"), ("0.22.3", "0.22.4")]


def migrate(root: Path, *applies, start: int = 0) -> None:
    edges = EDGES[start:]
    migrations = [Migration(a, b, (Step(f"s{i}", "s", "root", lambda c: True, apply),))
                  for i, ((a, b), apply) in enumerate(zip(edges, applies, strict=False))]
    run(discover(root), migrations, reporter=Reporter(), evidence=None)


def records(root: Path, kind: str) -> list[dict]:
    lines = (root / ".upgrade" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    return [r["data"] for r in map(json.loads, lines) if r["type"] == kind]


def intents(root: Path) -> list[list[dict]]:
    return [d["operations"] for d in records(root, "COMMIT_INTENT")]


def linked(root: Path, name: str = "file", alias: str = "link", data: bytes = b"baseline") -> int:
    if not supports(root, "hardlinks"):
        pytest.skip("hard links are not available here")
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(data)
    os.link(root / name, root / alias)
    return (root / name).stat().st_ino


def same(a: Path, b: Path, ino: int, data: bytes = b"baseline") -> None:
    assert (a.read_bytes(), b.read_bytes()) == (data, data)
    assert a.samefile(b) and a.stat().st_ino == ino


# --- DP9a: a backup holding a name of an in-place inode is kept until its undo ---


def test_in_place_then_delete_rolls_back_into_the_original_inode(tmp_path):
    # The reviewer's witness (structural_drop).
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"migrated"), lambda c: c.home.remove("file"))
    assert not f.exists() and alias.read_bytes() == b"migrated"
    assert not records(tmp_path, "BACKUP_PRUNED")  # the DELETE backup is the inode's other name
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)


def test_in_place_and_delete_in_one_transaction(tmp_path):
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)

    def both(c):
        c.home.write_in_place("file", b"migrated")
        c.home.remove("file")

    migrate(tmp_path, both)
    assert not f.exists() and alias.read_bytes() == b"migrated"
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)


def test_moved_then_deleted_in_later_commits(tmp_path):
    # MOVE without a kept copy (the in-place undo covers the bytes), then DELETE of the destination:
    # the DELETE backup is that inode's name and is kept.
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"migrated"),
            lambda c: c.home.move("file", "relocated"), lambda c: c.home.remove("relocated"))
    assert not f.exists() and not (tmp_path / "relocated").exists()
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)
    assert not (tmp_path / "relocated").exists()


def test_directory_moved_then_deleted(tmp_path):
    # The MOVE of the parent keeps a COPY of the tree; the later DELETE's backup holds the real tree
    # (the in-place inode) and is kept, so undo renames the real tree back.
    f, alias = tmp_path / "d" / "file", tmp_path / "link"
    ino = linked(tmp_path, "d/file")
    migrate(tmp_path, lambda c: c.home.write_in_place("d/file", b"migrated"),
            lambda c: c.home.move("d", "e"), lambda c: c.home.remove("e"))
    assert not (tmp_path / "d").exists() and alias.read_bytes() == b"migrated"
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)


def test_moved_into_a_new_directory_then_deleted(tmp_path):
    # The DELETE of an implicit parent the MOVE created is "covered" by that parent; its backup
    # still holds the in-place inode and is kept.
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"migrated"),
            lambda c: c.home.move("file", "new/file"), lambda c: c.home.remove("new"))
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)
    assert not (tmp_path / "new").exists()


def test_unrelated_delete_after_in_place_is_still_pruned(tmp_path):
    # Retention is by identity: a covered backup that holds no in-place inode is pruned as before.
    linked(tmp_path)
    (tmp_path / "other").write_bytes(b"x")
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"migrated"),
            lambda c: c.home.write_bytes("other", b"y"), lambda c: c.home.remove("other"))
    pruned = {d["backup"] for d in records(tmp_path, "BACKUP_PRUNED")}
    delete = next(op for op in intents(tmp_path)[2] if op["kind"] == "DELETE")
    assert pruned == {delete["backup"]}
    rollback(discover(tmp_path), reporter=Reporter())
    assert (tmp_path / "other").read_bytes() == b"x"


# --- DP9b: promotion follows the journaled identity, not the path ---


def reuse(root: Path) -> tuple[int, int]:
    """file (in place) moved away; source (with a hard link source-link) moved onto ``file``."""
    ino = linked(root, "file", "file-link")
    source_ino = linked(root, "source", "source-link", b"independent original")

    def moves(c):
        c.home.move("file", "relocated")
        c.home.move("source", "file")

    migrate(root, lambda c: c.home.write_in_place("file", b"migrated"), moves,
            lambda c: c.home.write_bytes("file", b"new bytes"))
    return ino, source_ino


def test_reused_path_with_distinct_hard_linked_data_is_replaced_as_usual(tmp_path):
    # The reviewer's witness (reused_path).
    ino, source_ino = reuse(tmp_path)
    alias = tmp_path / "source-link"
    assert (tmp_path / "file").read_bytes() == b"new bytes"
    assert alias.read_bytes() == b"independent original" and alias.stat().st_ino == source_ino
    assert [op.get("inplace", False) for op in intents(tmp_path)[2]] == [False]
    rollback(discover(tmp_path), reporter=Reporter())
    same(tmp_path / "file", tmp_path / "file-link", ino)
    # No migrated bytes stay behind on either inode. ``source`` itself is restored from the MOVE's
    # kept copy (an ordinary file: only in-place inodes are kept across rollback, DESIGN 4.6).
    assert (tmp_path / "source").read_bytes() == b"independent original"
    assert alias.read_bytes() == b"independent original" and alias.stat().st_ino == source_ino
    assert not (tmp_path / "relocated").exists()


def test_a_journal_without_identities_still_infers_from_the_live_path(tmp_path):
    ino = linked(tmp_path)
    op = {"kind": "REPLACE", "inplace": True, "path": str(tmp_path / "file")}
    assert txn.carried_inodes([op]) == {((tmp_path / "file").stat().st_dev, ino)}
    recorded = dict(op, identity=[1, 2])
    assert txn.carried_inodes([recorded]) == {(1, 2)}  # recorded: the live path is not consulted


# --- DP9c: one image per inode in a transaction ---


def two_names(c):
    c.home.write_bytes("file", b"second")
    c.home.write_bytes("link", b"third")
    assert (c.home.read_bytes("file"), c.home.read_bytes("link")) == (b"third", b"third")


def test_two_writes_through_hard_link_names_roll_back_immediately(tmp_path):
    # The reviewer's witness (two_alias_writes).
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"), two_names)
    same(f, alias, ino, b"third")
    assert [len(ops) for ops in intents(tmp_path)] == [1, 1]  # one operation for the inode
    assert records(tmp_path, "TXN_COMMITTED")[-1]["written"]["root/file"]["sha256"] == \
        hashlib.sha256(b"third").hexdigest()  # the fingerprint is the inode's last write
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)


def test_in_place_through_one_name_then_writes_through_another_in_one_transaction(tmp_path):
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)

    def apply(c):
        c.home.write_in_place("file", b"first")
        assert c.home.read_bytes("link") == b"first"  # every name reads the inode's image
        c.home.write_bytes("link", b"second")
        c.home.write_text("link", "third")
        assert c.home.read_bytes("file") == b"third"

    migrate(tmp_path, apply)
    same(f, alias, ino, b"third")
    assert [[op.get("inplace") for op in ops] for ops in intents(tmp_path)] == [[True]]
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)


def test_store_through_another_name_of_an_in_place_inode_is_refused_before_intent(tmp_path):
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)

    def apply(c):
        c.home.write_in_place("file", b"first")
        c.home.store("link")

    # Windows refuses earlier: the other hard link is no known store name (engine.home.linked_fault).
    reason = "writes in place" if RESOLVES_LINKS else "hard links, and not all of them are known"
    with pytest.raises(MigrationRolledBackError, match=reason):
        migrate(tmp_path, apply)
    same(f, alias, ino)
    assert not records(tmp_path, "COMMIT_INTENT")


def test_three_names_across_three_commits(tmp_path):
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)
    os.link(f, tmp_path / "third-name")

    def mixed(c):
        c.home.write_bytes("third-name", b"x")
        c.home.write_bytes("file", b"y")

    migrate(tmp_path, lambda c: c.home.write_in_place("link", b"first"), two_names, mixed)
    same(f, tmp_path / "third-name", ino, b"y")
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)
    same(f, tmp_path / "third-name", ino)


def test_interrupted_commit_of_the_shared_image_recovers_and_rolls_back(tmp_path):
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"))
    result = subprocess.run([sys.executable, __file__, str(tmp_path), "commit-two-names"],
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"})
    assert result.returncode == 70, result.stderr
    outcome = recover(discover(tmp_path), reporter=Reporter())
    assert outcome is not None and outcome.outcome == "completed"
    same(f, alias, ino, b"third")
    rollback(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)


# --- interrupted undo of the chains above ---

CHAINS = {
    "delete": (lambda c: c.home.write_in_place("file", b"migrated"), lambda c: c.home.remove("file")),
    "move-delete": (lambda c: c.home.write_in_place("file", b"migrated"),
                    lambda c: c.home.move("file", "relocated"), lambda c: c.home.remove("relocated")),
    "two-names": (lambda c: c.home.write_in_place("file", b"first"), two_names),
}


@pytest.mark.parametrize(("chain", "cut"), [
    (chain, cut) for chain in sorted(CHAINS) for cut in ("after-relink", "mid-restore", "after-restore")
    if (chain, cut) != ("two-names", "after-relink")  # no name is re-linked in that chain
])
def test_interrupted_undo(tmp_path, chain, cut):
    f, alias = tmp_path / "file", tmp_path / "link"
    ino = linked(tmp_path)
    migrate(tmp_path, *CHAINS[chain])
    result = subprocess.run([sys.executable, __file__, str(tmp_path), cut], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 70, result.stderr
    assert alias.stat().st_ino == ino  # the inode survives every cut
    recover(discover(tmp_path), reporter=Reporter())
    same(f, alias, ino)
    assert recover(discover(tmp_path), reporter=Reporter()) is None


if __name__ == "__main__":
    root, cut = Path(sys.argv[1]), sys.argv[2]
    if cut == "commit-two-names":
        migrate(root, two_names, start=1)  # HERMES_UPGRADE_CRASH_IN_OP=0: after the shared write
        sys.exit(3)
    real_replace, real_write = recovery.replace, recovery.write_into

    def relink(source, dest):
        real_replace(source, dest)
        relinked = Path(dest).name in ("file", "relocated") and "backup" in Path(source).parts
        if cut == "after-relink" and relinked:
            os._exit(70)

    def restore(path, source):
        data = source.read_bytes()
        if cut == "mid-restore" and data == b"baseline":
            with open(path, "r+b") as out:  # noqa: PTH123 -- the same inode, as write_into opens it
                out.truncate(0)
                out.write(data[:3])
                out.flush()
                os.fsync(out.fileno())
            os._exit(70)
        real_write(path, source)
        if cut == "after-restore" and data == b"baseline":
            os._exit(70)

    recovery.replace, recovery.write_into = relink, restore
    rollback(discover(root), reporter=Reporter())
    sys.exit(3)  # the cut was never reached
