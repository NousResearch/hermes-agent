"""Baseline chains across transactions (third desktop fix round, review-desktop-fix2/REVIEW.md).

DP1a: a refused ``rmdir`` is journaled as refused (``OP_DONE`` ``refused``); it made no pre-image,
so it neither covers a later removal's backup nor is pruned, also when the journal is replayed.
DP9 (owner ruling A carried): once a file has an in-place undo in the baseline chain, a later write
to that inode in a later transaction is in place too, so the inode survives and baseline rollback
restores every name; a store on such a file is refused before intent.
"""

import errno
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
from hermes_upgrade.engine.runner import MigrationRolledBackError, finalize, recover, rollback, run

EDGES = [("0.22.0", "0.22.1"), ("0.22.1", "0.22.2"), ("0.22.2", "0.22.3")]


def migrate(root: Path, *applies) -> None:
    migrations = [Migration(a, b, (Step(f"s{i}", "s", "root", lambda c: True, apply),))
                  for i, ((a, b), apply) in enumerate(zip(EDGES, applies, strict=False))]
    run(discover(root), migrations, reporter=Reporter(), evidence=None)


def records(root: Path, kind: str) -> list[dict]:
    lines = (root / ".upgrade" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r["type"] == kind]


# --- DP1a ---


def refuse_first(monkeypatch, d: Path, times: int = 1) -> list[int]:
    """The first ``times`` native removals of ``d`` refuse transiently (EBUSY)."""
    native, attempts = os.rmdir, [0]

    def rmdir(path, *args, **kwargs):
        if Path(path) == d:
            attempts[0] += 1
            if attempts[0] <= times:
                raise OSError(errno.EBUSY, "transient directory removal refusal")
        return native(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir)
    return attempts


def test_refused_removal_then_removal_rolls_back_to_the_directory(tmp_path, monkeypatch):
    # The reviewer's witness: txn 1's rmdir is refused, txn 2 removes the same directory.
    d = tmp_path / "d"
    d.mkdir()
    os.utime(d, ns=(1_600_000_000_000_000_000, 1_600_000_005_000_000_000))
    attempts = refuse_first(monkeypatch, d)
    op = lambda c: c.home.rmdir("d")  # noqa: E731
    migrate(tmp_path, op, op)
    monkeypatch.undo()
    assert attempts == [2] and not d.exists()
    done = [r["data"] for r in records(tmp_path, "OP_DONE")]
    assert [x.get("refused", False) for x in done] == [True, False]
    assert not records(tmp_path, "BACKUP_PRUNED")  # the second removal's record is the baseline one
    rollback(discover(tmp_path), reporter=Reporter())
    assert d.is_dir() and d.stat().st_mtime_ns == 1_600_000_005_000_000_000


def test_refused_removal_is_no_baseline_operation_on_replay(tmp_path):
    # The same chain where txn 1 is interrupted after the refusal and completed by recovery in a
    # new process: the replay keeps the journaled outcome, so nothing is pruned there either.
    d = tmp_path / "d"
    d.mkdir()
    (tmp_path / "f").write_bytes(b"baseline")
    result = subprocess.run([sys.executable, __file__, str(tmp_path), "refuse-then-crash"],
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "1"})
    assert result.returncode == 70, result.stderr
    assert d.is_dir()
    outcome = recover(discover(tmp_path), reporter=Reporter())
    assert outcome is not None and outcome.outcome == "completed"
    migrate_from(tmp_path, "0.22.1", "0.22.2", lambda c: c.home.rmdir("d"))
    assert not d.exists() and not records(tmp_path, "BACKUP_PRUNED")
    rollback(discover(tmp_path), reporter=Reporter())
    assert d.is_dir() and (tmp_path / "f").read_bytes() == b"baseline"


def test_refused_removal_leaves_nothing_for_finalize(tmp_path, monkeypatch):
    d = tmp_path / "d"
    d.mkdir()
    refuse_first(monkeypatch, d)
    migrate(tmp_path, lambda c: c.home.rmdir("d"))
    monkeypatch.undo()
    assert d.is_dir()
    finalize(discover(tmp_path))
    assert d.is_dir()
    assert not [p for p in (tmp_path / ".upgrade").rglob("*") if "backup" in p.parts and p.is_file()]


def migrate_from(root: Path, source: str, target: str, apply) -> None:
    run(discover(root), [Migration(source, target, (Step("s", "s", "root", lambda c: True, apply),))],
        reporter=Reporter(), evidence=None)


# --- DP9 ---


def linked(root: Path) -> tuple[Path, Path, int]:
    if not supports(root, "hardlinks"):
        pytest.skip("hard links are not available here")
    f, other = root / "file", root / "alias"
    f.write_bytes(b"baseline")
    os.link(f, other)
    return f, other, f.stat().st_ino


def assert_baseline(f: Path, other: Path, ino: int) -> None:
    assert (f.read_bytes(), other.read_bytes()) == (b"baseline", b"baseline")
    assert f.stat().st_ino == ino and f.samefile(other)


@pytest.mark.parametrize("name", ["file", "alias"])
def test_later_replacement_of_an_in_place_inode_is_in_place(tmp_path, name):
    # The reviewer's witness, through the same name and through the other name of the inode.
    f, other, ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"),
            lambda c: c.home.write_bytes(name, b"second"))
    assert (f.read_bytes(), other.read_bytes()) == (b"second", b"second")
    assert f.stat().st_ino == ino and f.samefile(other)
    intents = [r["data"]["operations"] for r in records(tmp_path, "COMMIT_INTENT")]
    assert [[op.get("inplace", False) for op in ops] for ops in intents] == [[True], [True]]
    rollback(discover(tmp_path), reporter=Reporter())
    assert_baseline(f, other, ino)


def test_three_commits_keep_the_inode(tmp_path):
    f, other, ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"),
            lambda c: c.home.write_bytes("file", b"second"),
            lambda c: c.home.write_text("alias", "third"))
    assert other.read_bytes() == b"third" and f.stat().st_ino == ino
    rollback(discover(tmp_path), reporter=Reporter())
    assert_baseline(f, other, ino)


def test_after_finalize_replacement_is_ordinary_again(tmp_path):
    f, other, ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"))
    finalize(discover(tmp_path))
    migrate_from(tmp_path, "0.22.1", "0.22.2", lambda c: c.home.write_bytes("file", b"second"))
    assert f.read_bytes() == b"second" and other.read_bytes() == b"first"
    assert f.stat().st_ino != ino and other.stat().st_ino == ino


def test_store_on_an_in_place_file_is_refused_before_intent(tmp_path):
    # A store is staged with its sidecars and published by replacement; it cannot be in place.
    (tmp_path / "s.db").write_bytes(b"")
    migrate(tmp_path, lambda c: c.home.write_in_place("s.db", b"x"))
    with pytest.raises(MigrationRolledBackError, match="wrote in place"):
        migrate_from(tmp_path, "0.22.1", "0.22.2", lambda c: c.home.store("s.db"))
    assert (tmp_path / "s.db").read_bytes() == b"x"


@pytest.mark.parametrize("cut", ["first-mid-restore", "first-after-restore"])
def test_interrupted_undo_of_the_chain(tmp_path, cut):
    # The second write goes through the other name. Its pre-image (b"first") is pruned by inode
    # identity: the first write's image of the same inode is retained and is all undo writes back
    # (DP9d; an interrupted rewrite by a MOVE undo: test_move_inode_chain). Each cut is a real crash.
    f, other, ino = linked(tmp_path)
    migrate(tmp_path, lambda c: c.home.write_in_place("file", b"first"),
            lambda c: c.home.write_bytes("alias", b"second" * 4096))
    lines = (tmp_path / ".upgrade" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    first, second = (r["data"]["operations"][0] for r in records if r["type"] == "COMMIT_INTENT")
    assert [r["data"]["backup"] for r in records if r["type"] == "BACKUP_PRUNED"] == [second["backup"]]
    assert first["identity"] == second["identity"]
    result = subprocess.run([sys.executable, __file__, str(tmp_path), cut], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 70, result.stderr
    assert f.samefile(other) and f.stat().st_ino == ino  # never a second inode, even mid-undo
    recover(discover(tmp_path), reporter=Reporter())
    assert_baseline(f, other, ino)
    assert recover(discover(tmp_path), reporter=Reporter()) is None


if __name__ == "__main__":
    root, cut = Path(sys.argv[1]), sys.argv[2]
    if cut == "refuse-then-crash":
        native = os.rmdir

        def refuse(path, *args, **kwargs):
            if Path(path) == root / "d":
                raise OSError(errno.EBUSY, "transient directory removal refusal")
            return native(path, *args, **kwargs)

        os.rmdir = refuse

        def both(c):
            c.home.rmdir("d")
            c.home.write_bytes("f", b"migrated")

        migrate_from(root, "0.22.0", "0.22.1", both)  # HERMES_UPGRADE_CRASH_IN_OP=1: after op 1
        sys.exit(3)
    real_write, writes = recovery.write_into, [0]

    def restore(path, source):
        writes[0] += 1
        data = source.read_bytes()
        if cut.endswith("mid-restore") and data.startswith(b"baseline"):
            with open(path, "r+b") as out:  # noqa: PTH123 -- the same inode, as write_into opens it
                out.truncate(0)
                out.write(data[: max(1, len(data) // 2)])
                out.flush()
                os.fsync(out.fileno())
            os._exit(70)
        real_write(path, source)
        if cut == "first-after-restore" and data == b"baseline":
            os._exit(70)

    recovery.write_into = restore
    rollback(discover(root), reporter=Reporter())
    sys.exit(3)  # the cut was never reached
