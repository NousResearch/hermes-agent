"""The ACL operation's scope and failure boundary (owner rulings D4 and D7).

Held homes stay outside a subtree grant, the DACL snapshot follows a moved installation, and an
entry whose DACL cannot be read or written is reported and left alone instead of stranding the
commit. In-memory DACL backend; the native backend is exercised in test_winacl_windows.py.
"""

import json
import shutil
from pathlib import Path

import pytest
from driver import Reporter

from hermes_upgrade.engine import winacl
from hermes_upgrade.engine.api import Hold, Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import recover, rollback, run

SID = "S-1-5-21-1-2-3-1001"
DEFAULT = "D:AI(A;OICIID;FA;;;SY)"
ACL_NOTICE = "acl-grant"  # engine.txn.ACL_NOTICE


class Cut(BaseException):
    """Ends the process's work mid-commit, like a power loss (not an error the engine handles)."""


class Fake(winacl.Backend):
    """DACLs keyed by path relative to ``base`` so that a moved tree keeps them."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.dacls: dict[str, str] = {}
        self.unreadable: set[str] = set()
        self.unwritable: set[str] = set()
        self.cut_after: int | None = None
        self.writes = 0

    def key(self, path: str) -> str:
        return Path(path).relative_to(self.base).as_posix()

    def read(self, path: str) -> str:
        if self.key(path) in self.unreadable:
            raise PermissionError(13, "synthetic descriptor read denial", path)
        return self.dacls.get(self.key(path), DEFAULT)

    def write(self, path: str, sddl: str) -> None:
        if self.key(path) in self.unwritable:
            raise PermissionError(13, "synthetic descriptor write denial", path)
        winacl.parse(sddl)
        self.dacls[self.key(path)] = sddl
        self.writes += 1
        if self.cut_after is not None and self.writes >= self.cut_after:
            self.cut_after = None
            raise Cut

    def granted(self) -> set[str]:
        return {k for k, v in self.dacls.items()
                if winacl.supported(v) and winacl.covers(v, SID, (self.base / k).is_dir())}


@pytest.fixture
def fake(tmp_path):
    backend = Fake(tmp_path / "home")
    winacl.use(backend)
    yield backend
    winacl.use(None)


def grant_root(*holds: Hold) -> Migration:
    def apply(c):
        c.home.grant_user_access("", SID, subtree=True)

    step = Step("acl", "acl", "root", lambda c: True, apply)
    return Migration("0.22.2", "0.22.3", (step,), holds=holds)


def held(name: str) -> Hold:
    return Hold("fixture", lambda view: "fixture hold" if view.profile == name else None)


def installation(root: Path) -> None:
    (root / "profiles/spare").mkdir(parents=True)
    (root / "profiles/spare/config.yaml").write_text("model: x\n")
    (root / "profiles/other").mkdir()
    (root / "profiles/other/config.yaml").write_text("model: x\n")
    (root / "unrelated").write_text("x")


def test_subtree_grant_never_enters_a_held_profile(tmp_path, fake):
    # HI-01: D7 keeps a held home byte- and descriptor-identical, also against a grant addressed
    # at its ancestor; the unheld neighbour is granted.
    root = tmp_path / "home"
    installation(root)
    result = run(discover(root), [grant_root(held("spare"))], reporter=Reporter(), evidence=None)
    assert [o.kind for o in result.owed] == ["held"]
    assert fake.granted() == {".", "profiles", "profiles/other", "profiles/other/config.yaml",
                              "unrelated"}
    rollback(discover(root), reporter=Reporter())
    assert fake.granted() == set()


def test_held_profile_reached_through_a_link_is_excluded_at_its_real_location(tmp_path, fake):
    # The held home's physical directory lies elsewhere under the root (profiles/alias -> named).
    root = tmp_path / "home"
    (root / "named").mkdir(parents=True)
    (root / "named/config.yaml").write_text("model: x\n")
    (root / "profiles").mkdir()
    try:
        # Path(...) spells the separator natively: Windows does not translate "/" in a link target.
        (root / "profiles/alias").symlink_to(Path("..", "named"), target_is_directory=True)
    except OSError:
        pytest.skip("no symlink privilege")
    run(discover(root), [grant_root(held("alias"))], reporter=Reporter(), evidence=None)
    assert fake.granted() == {".", "profiles"}


def test_snapshot_follows_a_moved_installation(tmp_path, fake):
    # HI-02: rollback after the installation moved restores every prior DACL (the snapshot keys
    # are relative to the journaled target, which the journal rebinds).
    root = tmp_path / "home"
    installation(root)
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    assert "unrelated" in fake.granted()
    moved = tmp_path / "moved"
    root.rename(moved)
    fake.base = moved
    rollback(discover(moved), reporter=Reporter())
    assert fake.granted() == set()


def test_interrupted_grant_replays_and_rolls_back_after_a_move(tmp_path, fake):
    root = tmp_path / "home"
    installation(root)
    fake.cut_after = 1
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    assert len(fake.granted()) == 1
    moved = tmp_path / "moved"
    shutil.move(root, moved)
    fake.base = moved
    result = recover(discover(moved), reporter=Reporter())
    assert result is not None and result.outcome == "completed"
    assert "profiles/spare/config.yaml" in fake.granted() and "unrelated" in fake.granted()
    rollback(discover(moved), reporter=Reporter())
    assert fake.granted() == set()


def test_unreadable_target_descriptor_is_reported_and_commits(tmp_path, fake):
    # HI-03: the release's grant only warns when it cannot read the DACL (v0.22.3
    # hermes_dir_acl.py:275-310); the migration commits, nothing unjournaled is written, the
    # entry is reported and recovery has nothing to do.
    root = tmp_path / "home"
    installation(root)
    fake.unreadable = {".", "profiles/other/config.yaml"}
    result = run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    assert result.completed == 1
    assert "." not in fake.dacls and "profiles/other/config.yaml" not in fake.dacls
    assert "unrelated" in fake.granted()
    (entry,) = [o for o in result.owed if o.kind == ACL_NOTICE]
    assert entry.home == "root" and "the home directory" in entry.message
    assert "profiles/other/config.yaml" in entry.message
    assert recover(discover(root), reporter=Reporter()) is None
    fake.unreadable = set()
    rollback(discover(root), reporter=Reporter())
    assert fake.granted() == set() and "." not in fake.dacls


def test_failed_write_is_reported(tmp_path, fake):
    root = tmp_path / "home"
    installation(root)
    fake.unwritable = {"unrelated"}
    result = run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    (entry,) = [o for o in result.owed if o.kind == ACL_NOTICE]
    assert "unrelated" in entry.message and "unrelated" not in fake.dacls


def test_replay_retries_a_write_that_failed_before_a_crash(tmp_path, fake):
    # The snapshot is the only durable state before OP_DONE: a replay retries every write.
    root = tmp_path / "home"
    installation(root)
    (root / "z-last").write_text("x")
    fake.unwritable = {"unrelated"}
    fake.cut_after = 5  # after the failed write, before the operation is acknowledged
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    fake.unwritable = set()
    result = recover(discover(root), reporter=Reporter())
    assert result is not None and result.outcome == "completed"
    assert "unrelated" in fake.granted()  # replay retried the write and it succeeded
    assert not [o for o in result.owed if o.kind == ACL_NOTICE]


def test_damaged_snapshot_is_corruption_not_a_grant_failure(tmp_path, fake):
    root = tmp_path / "home"
    installation(root)
    fake.cut_after = 1
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    (snapshot,) = [p for p in (root / ".upgrade").rglob("*") if p.is_file() and "backup" in p.parts]
    snapshot.write_text("{not json")
    with pytest.raises(Exception, match="damaged ACL snapshot"):
        recover(discover(root), reporter=Reporter())
    assert (root / ".upgrade").exists()


CONDITIONAL = 'D:(XA;;FR;;;WD;(@User.Department == "demo"))'  # a conditional ACE: nested parentheses


def snapshots(root: Path) -> list[Path]:
    return [p for p in (root / ".upgrade").rglob("*") if p.is_file() and "backup" in p.parts]


def journal(root: Path, kind: str) -> list[dict]:
    lines = (root / ".upgrade/journal.jsonl").read_text().splitlines()
    return [r["data"] for r in map(json.loads, lines) if r["type"] == kind]


def test_missing_snapshot_of_an_acknowledged_grant_refuses_rollback(tmp_path, fake):
    # HI-02 (a): the snapshot of a completed grant is its only pre-image. Without it the undo would
    # report success and leave the ACE: refuse before any undo intent, with or without --force.
    root = tmp_path / "home"
    installation(root)
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    granted = fake.granted()
    (snapshot,) = snapshots(root)
    snapshot.unlink()
    for force in (False, True):
        with pytest.raises(UpgradeError, match="missing ACL snapshot"):
            rollback(discover(root), force=force, reporter=Reporter())
    assert fake.granted() == granted
    assert not journal(root, "UNDO_INTENT")
    assert recover(discover(root), reporter=Reporter()) is None


def test_unstarted_grant_needs_no_snapshot(tmp_path, fake, monkeypatch):
    # HI-02 (a), the other side: an operation that never started (no OP_DONE, no snapshot) is
    # rolled back by recovery without one.
    from hermes_upgrade.engine import txn

    root = tmp_path / "home"
    installation(root)

    def cut(op):
        raise Cut

    monkeypatch.setattr(txn, "forward_acl", cut)
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    monkeypatch.undo()
    assert not snapshots(root) and fake.writes == 0
    result = recover(discover(root), rollback=True, reporter=Reporter())
    assert result is not None and result.outcome == "rolled-back"
    assert fake.writes == 0 and fake.granted() == set()


def test_later_dacl_edit_refuses_ordinary_rollback(tmp_path, fake):
    # HI-02 (b): the post-grant DACL is recorded (OP_DONE acl_after); a later edit is a changed
    # path, as a changed file is: no overwrite without --force.
    root = tmp_path / "home"
    installation(root)
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    (done,) = [d for d in journal(root, "OP_DONE") if "acl_after" in d]
    assert done["acl_after"]["unrelated"] == fake.dacls["unrelated"]
    edited = fake.dacls["unrelated"] + "(A;;FR;;;WD)"
    fake.dacls["unrelated"] = edited
    with pytest.raises(ChangedPathError, match="access list changed since upgrade"):
        rollback(discover(root), reporter=Reporter())
    assert fake.dacls["unrelated"] == edited and "." in fake.granted()
    rollback(discover(root), force=True, reporter=Reporter())
    assert fake.granted() == set() and fake.dacls["unrelated"] == DEFAULT


def test_later_edit_of_an_entry_whose_write_failed_is_also_detected(tmp_path, fake):
    root = tmp_path / "home"
    installation(root)
    fake.unwritable = {"unrelated"}
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    fake.unwritable = set()
    fake.dacls["unrelated"] = "D:(A;;FR;;;WD)"
    with pytest.raises(ChangedPathError):
        rollback(discover(root), reporter=Reporter())
    assert fake.dacls["unrelated"] == "D:(A;;FR;;;WD)"


def test_unchanged_dacls_roll_back_after_a_move(tmp_path, fake):
    # The change check binds the recorded entries to the moved installation too.
    root = tmp_path / "home"
    installation(root)
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    moved = tmp_path / "moved"
    root.rename(moved)
    fake.base = moved
    fake.dacls["unrelated"] += "(A;;FR;;;WD)"
    with pytest.raises(ChangedPathError):
        rollback(discover(moved), reporter=Reporter())
    fake.dacls["unrelated"] = fake.dacls["unrelated"].removesuffix("(A;;FR;;;WD)")
    rollback(discover(moved), reporter=Reporter())
    assert fake.granted() == set()


def test_unsupported_descriptor_is_a_grant_failure_decided_before_intent(tmp_path, fake):
    # HI-03: a descriptor the parser cannot handle losslessly is never written; it is journaled with
    # the commit intent, reported once (durably: recovery has nothing to do), never strands the
    # commit, and rollback restores every other entry.
    root = tmp_path / "home"
    installation(root)
    fake.dacls["unrelated"] = CONDITIONAL
    result = run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    assert result.completed == 1
    (entry,) = [o for o in result.owed if o.kind == ACL_NOTICE]
    assert "unrelated" in entry.message
    (intent,) = journal(root, "COMMIT_INTENT")
    (op,) = [o for o in intent["operations"] if o["kind"] == "ACL"]
    assert op["acl"]["unsupported"] == ["unrelated"]
    assert fake.dacls["unrelated"] == CONDITIONAL
    assert "profiles/other/config.yaml" in fake.granted()
    assert recover(discover(root), reporter=Reporter()) is None
    rollback(discover(root), reporter=Reporter())
    assert fake.granted() == set() and fake.dacls["unrelated"] == CONDITIONAL


def test_descriptor_that_turns_unsupported_after_intent_is_reported(tmp_path, fake, monkeypatch):
    # The same boundary when the DACL changes between the pre-intent probe and the commit.
    from hermes_upgrade.engine import txn

    root = tmp_path / "home"
    installation(root)
    probe = txn.acl_unsupported

    def late(op):
        found = probe(op)
        fake.dacls["unrelated"] = CONDITIONAL
        return found

    monkeypatch.setattr(txn, "acl_unsupported", late)
    result = run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    (entry,) = [o for o in result.owed if o.kind == ACL_NOTICE]
    assert "unrelated" in entry.message and fake.dacls["unrelated"] == CONDITIONAL
    assert recover(discover(root), reporter=Reporter()) is None


def test_unsupported_descriptor_during_replay_is_reported_not_stranded(tmp_path, fake):
    root = tmp_path / "home"
    installation(root)
    fake.cut_after = 1
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    fake.dacls["unrelated"] = CONDITIONAL
    result = recover(discover(root), reporter=Reporter())
    assert result is not None and result.outcome == "completed"
    (entry,) = [o for o in result.owed if o.kind == ACL_NOTICE]
    assert "unrelated" in entry.message and fake.dacls["unrelated"] == CONDITIONAL


def edit_snapshot(root: Path, change) -> None:
    (snapshot,) = snapshots(root)
    data = json.loads(snapshot.read_text())
    change(data["entries"])
    snapshot.write_text(json.dumps(data))


@pytest.mark.parametrize("lost", [".", "unrelated"])
def test_incomplete_snapshot_refuses_rollback(tmp_path, fake, lost):
    # HI-02: a readable snapshot that lost one acknowledged pre-image is checked against the keys
    # its OP_DONE journaled: refused before any undo intent, with or without --force, never a
    # partial "success" that leaves that entry's grant in place.
    root = tmp_path / "home"
    installation(root)
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    (done,) = [d for d in journal(root, "OP_DONE") if "acl_entries" in d]
    assert lost in done["acl_entries"] and lost in fake.granted()
    granted = dict(fake.dacls)
    edit_snapshot(root, lambda entries: entries.pop(lost))
    for force in (False, True):
        with pytest.raises(UpgradeError, match="incomplete ACL snapshot") as refused:
            rollback(discover(root), force=force, reporter=Reporter())
        assert not isinstance(refused.value, ChangedPathError)  # --force cannot help
    assert fake.dacls == granted
    assert not journal(root, "UNDO_INTENT") and not journal(root, "UNDO_DONE")


def test_changed_snapshot_refuses_rollback(tmp_path, fake):
    # The same record (the snapshot's digest) catches a pre-image that was altered, not lost.
    root = tmp_path / "home"
    installation(root)
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    granted = dict(fake.dacls)
    edit_snapshot(root, lambda entries: entries["unrelated"].__setitem__(0, "D:(A;;FR;;;WD)"))
    with pytest.raises(UpgradeError, match="ACL snapshot changed"):
        rollback(discover(root), force=True, reporter=Reporter())
    assert fake.dacls == granted and not journal(root, "UNDO_INTENT")


def test_complete_snapshot_still_rolls_back(tmp_path, fake):
    # Control: the journaled keys and digest agree with an untouched snapshot.
    root = tmp_path / "home"
    installation(root)
    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    (done,) = [d for d in journal(root, "OP_DONE") if "acl_entries" in d]
    (snapshot,) = snapshots(root)
    assert sorted(json.loads(snapshot.read_text())["entries"]) == done["acl_entries"]
    rollback(discover(root), reporter=Reporter())
    assert fake.granted() == set()


@pytest.mark.parametrize("late", [CONDITIONAL, "D:(A;;FR;;;WD)"], ids=["unsupported", "supported"])
def test_rollback_after_replay_never_overwrites_a_late_dacl_edit(tmp_path, fake, late):
    # HI-03: the grant is cut after its first DACL write (the root); 'unrelated' is snapshotted
    # but not yet written, then edited by someone else. The replay neither writes over the edit
    # nor records it as the grant's result (it is reported), so an ordinary rollback after the
    # replay refuses instead of restoring the stale pre-image over it; --force restores.
    root = tmp_path / "home"
    installation(root)
    fake.cut_after = 1
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    assert fake.granted() == {"."}
    fake.dacls["unrelated"] = late
    result = recover(discover(root), reporter=Reporter())
    assert result is not None and result.outcome == "completed"
    (entry,) = [o for o in result.owed if o.kind == ACL_NOTICE]
    assert "unrelated" in entry.message and fake.dacls["unrelated"] == late
    (done,) = [d for d in journal(root, "OP_DONE") if "acl_after" in d]
    assert done["acl_after"]["unrelated"] == DEFAULT  # the pre-replay expectation, not the edit
    assert "profiles/other/config.yaml" in fake.granted()
    with pytest.raises(ChangedPathError, match="access list changed since upgrade"):
        rollback(discover(root), reporter=Reporter())
    assert fake.dacls["unrelated"] == late and "." in fake.granted()
    rollback(discover(root), force=True, reporter=Reporter())
    assert fake.granted() == set() and fake.dacls["unrelated"] == DEFAULT


def test_rollback_after_replay_with_no_late_edit_succeeds(tmp_path, fake):
    # Control for the test above: an untouched entry is written by the replay and rolls back.
    root = tmp_path / "home"
    installation(root)
    fake.cut_after = 1
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    result = recover(discover(root), reporter=Reporter())
    assert result is not None and not [o for o in result.owed if o.kind == ACL_NOTICE]
    rollback(discover(root), reporter=Reporter())
    assert fake.granted() == set()


def test_failed_write_expects_the_pre_image_not_the_dacl_found(tmp_path, fake, monkeypatch):
    # HI-03, first pass: a write that fails while the DACL is being changed by someone else does
    # not adopt what it then reads; the undo refuses without --force.
    root = tmp_path / "home"
    installation(root)
    write = fake.write

    def racing(path, sddl):
        if fake.key(path) == "unrelated":
            fake.dacls["unrelated"] = "D:(A;;FR;;;WD)"
            raise PermissionError(13, "synthetic descriptor write denial", path)
        write(path, sddl)

    monkeypatch.setattr(fake, "write", racing)
    result = run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    monkeypatch.undo()
    (entry,) = [o for o in result.owed if o.kind == ACL_NOTICE]
    assert "unrelated" in entry.message
    with pytest.raises(ChangedPathError):
        rollback(discover(root), reporter=Reporter())
    assert fake.dacls["unrelated"] == "D:(A;;FR;;;WD)"


def interrupted_undo(root: Path, fake: Fake) -> dict[str, str]:
    """Grant, then cut the ordinary rollback after its UNDO_INTENT and before any inverse."""
    from unittest.mock import patch

    from hermes_upgrade.engine import recovery

    run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    granted = dict(fake.dacls)
    with patch.object(recovery, "inverse", side_effect=Cut), pytest.raises(Cut):
        rollback(discover(root), reporter=Reporter())
    assert journal(root, "UNDO_INTENT") and not journal(root, "UNDO_DONE")
    assert fake.dacls == granted
    return granted


SNAPSHOT_DAMAGE = {
    "lost-root": (lambda entries: entries.pop("."), "incomplete ACL snapshot"),
    "lost-child": (lambda entries: entries.pop("unrelated"), "incomplete ACL snapshot"),
    "changed": (lambda entries: entries["unrelated"].__setitem__(0, "D:(A;;FR;;;WD)"),
                "ACL snapshot changed"),
}


@pytest.mark.parametrize("damage", sorted(SNAPSHOT_DAMAGE))
def test_resumed_undo_refuses_a_snapshot_damaged_since_its_intent(tmp_path, fake, damage):
    # HI-02, fourth review: the undo recovery resumes from its UNDO_INTENT validates the pending
    # acknowledged ACL snapshots (journaled keys and digest) before restoring anything. A
    # snapshot that lost or changed a pre-image refuses: no DACL restored, no UNDO_DONE, the undo
    # stays pending (also on a second attempt), and it completes once the snapshot is whole again.
    root = tmp_path / "home"
    installation(root)
    granted = interrupted_undo(root, fake)
    (snapshot,) = snapshots(root)
    whole = snapshot.read_bytes()
    change, message = SNAPSHOT_DAMAGE[damage]
    edit_snapshot(root, change)
    for _ in range(2):
        with pytest.raises(UpgradeError, match=message) as refused:
            recover(discover(root), reporter=Reporter())
        assert not isinstance(refused.value, ChangedPathError)
        assert fake.dacls == granted and not journal(root, "UNDO_DONE")
        assert len(journal(root, "UNDO_INTENT")) == 1
    snapshot.write_bytes(whole)
    outcome = recover(discover(root), reporter=Reporter())
    assert outcome is not None and outcome.outcome == "rolled-back"
    assert fake.granted() == set() and journal(root, "UNDO_DONE")


def test_resumed_undo_with_a_whole_snapshot_rolls_back(tmp_path, fake):
    # Control: the same interruption with an untouched snapshot resumes and restores everything.
    root = tmp_path / "home"
    installation(root)
    interrupted_undo(root, fake)
    outcome = recover(discover(root), reporter=Reporter())
    assert outcome is not None and outcome.outcome == "rolled-back"
    assert fake.granted() == set() and journal(root, "UNDO_DONE")


def cut_after_root_write(root: Path, fake: Fake) -> None:
    fake.cut_after = 1
    with pytest.raises(Cut):
        run(discover(root), [grant_root()], reporter=Reporter(), evidence=None)
    assert fake.granted() == {"."}


@pytest.mark.parametrize("entry", [".", "unrelated"], ids=["written", "unwritten"])
def test_replay_never_adopts_a_covered_dacl_edit(tmp_path, fake, entry):
    # HI-03, fourth review: covers() only proves a qualifying ACE exists. The grant is cut after
    # writing the root; then an owner edits a DACL keeping (written: the root) or adding
    # (unwritten: 'unrelated', with an extra ACE) a covering ACE. The live DACL is not the whole
    # computed post-image, so the replay keeps the pre-image expectation: recovery completes
    # without a notice and leaves the edit, an ordinary rollback refuses and keeps it, --force
    # restores the pre-grant DACL.
    root = tmp_path / "home"
    installation(root)
    cut_after_root_write(root, fake)
    if entry == ".":
        edit = fake.dacls["."].replace("OICIID;FA;;;SY", "OICIID;FR;;;SY")
    else:
        edit = f"D:AI(A;;FA;;;{SID})(A;;FR;;;WD)(A;OICIID;FA;;;SY)"
    assert edit != fake.dacls.get(entry, DEFAULT)
    fake.dacls[entry] = edit
    assert entry in fake.granted()
    result = recover(discover(root), reporter=Reporter())
    assert result is not None and result.outcome == "completed"
    assert not [o for o in result.owed if o.kind == ACL_NOTICE]
    assert fake.dacls[entry] == edit
    (done,) = [d for d in journal(root, "OP_DONE") if "acl_after" in d]
    assert done["acl_after"][entry] == DEFAULT  # the pre-replay expectation, not the edit
    with pytest.raises(ChangedPathError, match="access list changed since upgrade"):
        rollback(discover(root), reporter=Reporter())
    assert fake.dacls[entry] == edit
    rollback(discover(root), force=True, reporter=Reporter())
    assert fake.granted() == set() and fake.dacls[entry] == DEFAULT


def test_replay_adopts_the_grants_own_result_as_the_os_spells_it(tmp_path, fake):
    # Control: the root DACL written before the cut is the computed post-image, spelled by the
    # OS differently (rights as a mask, flags reordered): it is adopted, the replay writes the
    # rest, and the ordinary rollback succeeds.
    root = tmp_path / "home"
    installation(root)
    cut_after_root_write(root, fake)
    assert fake.dacls["."] == f"D:AI(A;OICIID;FA;;;SY)(A;OICI;FA;;;{SID})"
    fake.dacls["."] = f"D:AI(A;OICIID;FA;;;SY)(A;CIOI;0x1f01ff;;;{SID.lower()})"
    result = recover(discover(root), reporter=Reporter())
    assert result is not None and not [o for o in result.owed if o.kind == ACL_NOTICE]
    (done,) = [d for d in journal(root, "OP_DONE") if "acl_after" in d]
    assert done["acl_after"]["."] == fake.dacls["."]
    rollback(discover(root), reporter=Reporter())
    assert fake.granted() == set()
