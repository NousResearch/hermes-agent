"""Windows evidence for the ACL operation (owner ruling D4): the real ctypes backend on NTFS.

Run in the Windows VM (`win-run.sh <tree> admin|user <out> tests/engine/test_winacl_windows.py`);
skipped elsewhere. Each test states the claim it verifies (REPORT.md 'Windows evidence').
"""

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows ACLs")

MODIFY = "0x1301bf"  # read, write, execute and delete, but not FILE_ALL_ACCESS


def locked(sid: str, inherit: str = "OICI") -> str:
    """A protected DACL the release's test rejects but that still lets a standard user work."""
    return f"D:P(A;{inherit};FA;;;SY)(A;{inherit};FA;;;BA)(A;{inherit};{MODIFY};;;{sid})"


@pytest.fixture
def acl():
    from hermes_upgrade.engine import winacl

    backend = winacl.WindowsBackend()
    winacl.use(backend)
    yield backend
    winacl.use(None)


@pytest.fixture
def sid():
    from hermes_upgrade.passes.machine import _sid

    return _sid()


def show(label, text):
    print(f"[evidence] {label}: {text}")


def test_claim1_read_write_round_trip(tmp_path, acl, sid):
    """Claim 1/2: the calls work and the SDDL Windows emits parses; a protected DACL round-trips."""
    from hermes_upgrade.engine import winacl

    d = tmp_path / "d"
    d.mkdir()
    original = acl.read(str(d))
    show("fresh dir DACL", original)
    show("token user SID", sid)
    winacl.parse(original)
    acl.write(str(d), locked(sid))
    after = acl.read(str(d))
    show("after protected write", after)
    assert winacl.parse(after).flags.startswith("P")
    assert not winacl.covers(after, sid, True, acl.resolve)
    acl.write(str(d), original)
    show("after restore", acl.read(str(d)))
    assert acl.read(str(d)) == original


def test_claim2_inherited_user_ace_counts(tmp_path, acl, sid):
    """Claim 2: a fresh entry under the user's temp dir carries an inherited full-control ACE the
    release's test accepts (or not); printed for the record, and covers() agrees with granted()."""
    from hermes_upgrade.engine import winacl

    d = tmp_path / "e"
    d.mkdir()
    text = acl.read(str(d))
    show("covers(fresh dir)", winacl.covers(text, sid, True, acl.resolve))
    acl.write(str(d), winacl.granted(locked(sid), sid, True))
    text = acl.read(str(d))
    show("after grant", text)
    assert winacl.covers(text, sid, True, acl.resolve)


def test_claim3_grant_does_not_propagate(tmp_path, acl, sid):
    """Claim 3: SetFileSecurityW on a parent does not rewrite existing children (no propagation),
    and the appended ACE is last, as AddAccessAllowedAceEx appends."""
    from hermes_upgrade.engine import winacl

    parent = tmp_path / "p"
    parent.mkdir()
    child = parent / "c.txt"
    child.write_text("x")
    acl.write(str(parent), locked(sid))
    acl.write(str(child), locked(sid, ""))
    before_child = acl.read(str(child))
    acl.write(str(parent), winacl.granted(acl.read(str(parent)), sid, True))
    show("parent after grant", acl.read(str(parent)))
    assert acl.read(str(child)) == before_child
    aces = winacl.parse(acl.read(str(parent))).aces
    assert aces[-1].endswith(sid) or winacl.same_sid(aces[-1].split(";")[5], sid, acl.resolve)


def test_claim5_rename_keeps_inherited_aces(tmp_path, acl, sid):
    """Claim 5: a directory moved on the same volume keeps the inherited ACEs of where it was made."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    acl.write(str(a), f"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{sid})")
    acl.write(str(b), locked(sid))
    (a / "new").mkdir()
    made = acl.read(str(a / "new"))
    (a / "new").rename(b / "new")
    moved = acl.read(str(b / "new"))
    show("made in a", made)
    show("after move to b", moved)
    (b / "fresh").mkdir()
    show("made in b", acl.read(str(b / "fresh")))


def test_claim6_reparse_points_and_hard_links_are_skipped(tmp_path, acl):
    """Claim 6: the subtree walk skips junctions, symlinks (if creatable) and multi-link files."""
    from hermes_upgrade.engine import winacl

    root = tmp_path / "r"
    (root / "real").mkdir(parents=True)
    (root / "real/f.txt").write_text("x")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "junction"), str(root / "real")],
                   check=True, capture_output=True)
    os.link(root / "real/f.txt", root / "hard.txt")
    try:
        (root / "sym").symlink_to(root / "real", target_is_directory=True)
    except OSError:
        show("symlink", "not creatable for this account")
    walked = winacl.entries(str(root), True, str(root / ".upgrade"))
    found = {Path(p).relative_to(root).as_posix() for p, _ in walked}
    show("walk", sorted(found))
    assert "junction" not in found and "sym" not in found
    assert "hard.txt" not in found and "real/f.txt" not in found  # f.txt has two names now
    with pytest.raises(OSError):
        winacl.entries(str(root / "junction"), True, str(root / ".upgrade"))


def test_claim7_engine_commit_and_rollback(tmp_path, acl, sid):
    """Claim 7: grant through a real transaction, then rollback restores every DACL."""
    from driver import Reporter
    from test_datum_verification import apply_to

    from hermes_upgrade.engine import winacl
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import rollback

    root = tmp_path / "home"
    (root / "cron").mkdir(parents=True)
    (root / "cron/jobs.json").write_text("{}")
    acl.write(str(root), locked(sid))
    for p in (root / "cron", root / "cron/jobs.json"):
        acl.write(str(p), locked(sid, "OICI" if p.is_dir() else ""))
    before = {p: acl.read(str(p)) for p in (root, root / "cron", root / "cron/jobs.json")}

    def apply(c):
        c.home.mkdir("skills")
        assert c.home.user_access("cron", sid) is False
        c.home.grant_user_access("", sid, subtree=True)

    apply_to(root, apply)
    for p in (root, root / "cron", root / "cron/jobs.json", root / "skills"):
        text = acl.read(str(p))
        show(f"after commit {p.name}", text)
        assert winacl.covers(text, sid, p.is_dir(), acl.resolve)
    rollback(discover(root), reporter=Reporter())
    assert not (root / "skills").exists()
    for p, text in before.items():
        assert acl.read(str(p)) == text


def test_held_profile_is_outside_a_native_subtree_grant(tmp_path, acl, sid):
    """HI-01 on NTFS: a subtree grant at the root never changes a held profile's descriptors,
    while an unheld neighbour and the root are granted; rollback restores the root's DACL."""
    from unittest.mock import Mock

    from hermes_upgrade.engine import winacl
    from hermes_upgrade.engine.api import Hold, Migration, Reporter, Step
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import rollback, run

    root = tmp_path / "home"
    for name in ("spare", "other"):
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text("model: x\n")
    for entry in (root, *sorted(root.rglob("*"))):  # SetFileSecurityW does not propagate
        acl.write(str(entry), locked(sid, "OICI" if entry.is_dir() else ""))
    held = root / "profiles" / "spare"
    before = {p: acl.read(str(p)) for p in (held, held / "config.yaml")}

    def grant(c):
        c.home.grant_user_access("", sid, subtree=True)

    hold = Hold("fixture", lambda view: "fixture hold" if view.profile == "spare" else None)
    migration = Migration("0.22.2", "0.22.3", (Step("acl", "acl", "root", lambda c: True, grant),),
                          holds=(hold,))
    result = run(discover(root), [migration], reporter=Mock(spec=Reporter), evidence=None)
    assert [o.kind for o in result.owed] == ["held"]
    assert {p: acl.read(str(p)) for p in before} == before
    for p in (root, root / "profiles" / "other", root / "profiles" / "other" / "config.yaml"):
        assert winacl.covers(acl.read(str(p)), sid, p.is_dir(), acl.resolve), p
    rollback(discover(root), reporter=Mock(spec=Reporter))
    assert not winacl.covers(acl.read(str(root)), sid, True, acl.resolve)


def _grant_root(root, sid):
    from unittest.mock import Mock

    from hermes_upgrade.engine.api import Migration, Reporter, Step
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import run

    def grant(c):
        c.home.grant_user_access("", sid, subtree=True)

    migration = Migration("0.22.2", "0.22.3", (Step("acl", "acl", "root", lambda c: True, grant),))
    return run(discover(root), [migration], reporter=Mock(spec=Reporter), evidence=None)


def _locked_tree(root, acl, sid):
    (root / "cron").mkdir(parents=True)
    (root / "cron/jobs.json").write_text("{}")
    for entry in (root, *sorted(root.rglob("*"))):
        acl.write(str(entry), locked(sid, "OICI" if entry.is_dir() else ""))
    return {p: acl.read(str(p)) for p in (root, *sorted(root.rglob("*")))}


def test_later_dacl_edit_refuses_native_rollback(tmp_path, acl, sid):
    """HI-02 on NTFS: the post-grant DACL is recorded as Windows spells it; a later edit refuses an
    ordinary rollback (no overwrite), --force restores the pre-grant DACLs."""
    from unittest.mock import Mock

    from hermes_upgrade.engine.api import Reporter
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.recovery import ChangedPathError
    from hermes_upgrade.engine.runner import rollback

    root = tmp_path / "home"
    before = _locked_tree(root, acl, sid)
    _grant_root(root, sid)
    edited = acl.read(str(root / "cron")) + "(A;OICI;FR;;;WD)"
    acl.write(str(root / "cron"), edited)
    edited = acl.read(str(root / "cron"))
    show("edited after grant", edited)
    with pytest.raises(ChangedPathError):
        rollback(discover(root), reporter=Mock(spec=Reporter))
    assert acl.read(str(root / "cron")) == edited
    rollback(discover(root), force=True, reporter=Mock(spec=Reporter))
    assert {p: acl.read(str(p)) for p in before} == before


def test_unedited_native_grant_rolls_back(tmp_path, acl, sid):
    """HI-02 control on NTFS: the recorded post-grant DACL equals what Windows reads back, so an
    ordinary rollback is not refused."""
    from unittest.mock import Mock

    from hermes_upgrade.engine.api import Reporter
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import rollback

    root = tmp_path / "home"
    before = _locked_tree(root, acl, sid)
    _grant_root(root, sid)
    rollback(discover(root), reporter=Mock(spec=Reporter))
    assert {p: acl.read(str(p)) for p in before} == before


def test_missing_snapshot_refuses_native_rollback(tmp_path, acl, sid):
    """HI-02 on NTFS: without the retained snapshot the grant is not reported as undone."""
    from unittest.mock import Mock

    from hermes_upgrade.engine import winacl
    from hermes_upgrade.engine.api import Reporter, UpgradeError
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import rollback

    root = tmp_path / "home"
    _locked_tree(root, acl, sid)
    _grant_root(root, sid)
    (snapshot,) = [p for p in (root / ".upgrade").rglob("*") if p.is_file() and "backup" in p.parts]
    snapshot.unlink()
    with pytest.raises(UpgradeError, match="missing ACL snapshot"):
        rollback(discover(root), force=True, reporter=Mock(spec=Reporter))
    assert winacl.covers(acl.read(str(root)), sid, True, acl.resolve)


def test_conditional_ace_is_reported_and_not_written(tmp_path, acl, sid):
    """HI-03 on NTFS: an entry whose DACL holds a conditional ACE (nested parentheses in SDDL) is
    left as it is and reported once; the commit completes and nothing is pending."""
    from unittest.mock import Mock

    from hermes_upgrade.engine import winacl
    from hermes_upgrade.engine.api import Reporter
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import recover, rollback

    root = tmp_path / "home"
    before = _locked_tree(root, acl, sid)
    entry = root / "cron/jobs.json"
    conditional = (f"D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;{MODIFY};;;{sid})"
                   '(XA;;FR;;;WD;(@User.Department == "demo"))')
    acl.write(str(entry), conditional)
    native = acl.read(str(entry))
    show("conditional ACE as Windows spells it", native)
    assert not winacl.supported(native)
    result = _grant_root(root, sid)
    notices = [o for o in result.owed if o.kind == "acl-grant"]
    assert len(notices) == 1 and "cron/jobs.json" in notices[0].message
    assert acl.read(str(entry)) == native
    assert winacl.covers(acl.read(str(root)), sid, True, acl.resolve)
    assert recover(discover(root), reporter=Mock(spec=Reporter)) is None
    rollback(discover(root), reporter=Mock(spec=Reporter))
    assert acl.read(str(entry)) == native
    assert acl.read(str(root)) == before[root]
    acl.write(str(entry), before[entry])


def test_incomplete_snapshot_refuses_native_rollback(tmp_path, acl, sid):
    """HI-02 on NTFS: a snapshot that lost one acknowledged pre-image is refused against the keys
    the OP_DONE journaled (also with --force); no DACL is restored, nothing reported undone."""
    import json
    from unittest.mock import Mock

    from hermes_upgrade.engine.api import Reporter, UpgradeError
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import rollback

    root = tmp_path / "home"
    _locked_tree(root, acl, sid)
    _grant_root(root, sid)
    granted = {p: acl.read(str(p)) for p in (root, *sorted((root / "cron").rglob("*")), root / "cron")}
    (snapshot,) = [p for p in (root / ".upgrade").rglob("*") if p.is_file() and "backup" in p.parts]
    data = json.loads(snapshot.read_text(encoding="utf-8"))
    del data["entries"]["cron/jobs.json"]
    snapshot.write_text(json.dumps(data), encoding="utf-8")
    for force in (False, True):
        with pytest.raises(UpgradeError, match="incomplete ACL snapshot"):
            rollback(discover(root), force=force, reporter=Mock(spec=Reporter))
    assert {p: acl.read(str(p)) for p in granted} == granted


class _Cut(BaseException):
    """A power loss mid-commit (not an error the engine handles)."""


@pytest.mark.parametrize("late", ["supported", "conditional"])
def test_late_edit_before_replay_refuses_native_rollback(tmp_path, acl, sid, late):
    """HI-03 on NTFS: the grant is cut after its first DACL write; cron/jobs.json is snapshotted
    but not yet written, then edited. Recovery completes without writing over the edit (one
    notice), and the ordinary rollback after the replay refuses instead of restoring the stale
    pre-image over it; --force restores every pre-grant DACL."""
    from unittest.mock import Mock

    from hermes_upgrade.engine.api import Reporter
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.recovery import ChangedPathError
    from hermes_upgrade.engine.runner import recover, rollback

    root = tmp_path / "home"
    before = _locked_tree(root, acl, sid)
    entry = root / "cron/jobs.json"
    write = acl.write
    writes = []

    def cut(path, sddl):
        write(path, sddl)
        writes.append(path)
        raise _Cut

    acl.write = cut
    with pytest.raises(_Cut):
        _grant_root(root, sid)
    acl.write = write
    assert len(writes) == 1 and Path(writes[0]) != entry
    edit = (locked(sid, "") + "(A;;FR;;;WD)" if late == "supported"
            else locked(sid, "") + '(XA;;FR;;;WD;(@User.Department == "demo"))')
    acl.write(str(entry), edit)
    native = acl.read(str(entry))
    show(f"late {late} edit as Windows spells it", native)
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result is not None and result.outcome == "completed"
    notices = [o for o in result.owed if o.kind == "acl-grant"]
    assert len(notices) == 1 and "cron/jobs.json" in notices[0].message
    assert acl.read(str(entry)) == native
    with pytest.raises(ChangedPathError):
        rollback(discover(root), reporter=Mock(spec=Reporter))
    assert acl.read(str(entry)) == native
    rollback(discover(root), force=True, reporter=Mock(spec=Reporter))
    assert {p: acl.read(str(p)) for p in before} == before


def _cut_after_first_write(root, acl, sid):
    write = acl.write
    writes = []

    def cut(path, sddl):
        write(path, sddl)
        writes.append(path)
        raise _Cut

    acl.write = cut
    try:
        with pytest.raises(_Cut):
            _grant_root(root, sid)
    finally:
        acl.write = write
    assert len(writes) == 1 and Path(writes[0]) == root


def test_unedited_native_replay_rolls_back(tmp_path, acl, sid):
    """HI-03 control on NTFS: the root DACL written before the cut, as Windows reads it back, is the
    grant's whole computed result (winacl.same), so the replay adopts it and an ordinary rollback
    after the replay restores every pre-grant DACL."""
    from unittest.mock import Mock

    from hermes_upgrade.engine import winacl
    from hermes_upgrade.engine.api import Reporter
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import recover, rollback

    root = tmp_path / "home"
    before = _locked_tree(root, acl, sid)
    _cut_after_first_write(root, acl, sid)
    native = acl.read(str(root))
    show("root after the cut write", native)
    assert winacl.same(native, winacl.granted(before[root], sid, True), acl.resolve)
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result is not None and result.outcome == "completed"
    assert not [o for o in result.owed if o.kind == "acl-grant"]
    rollback(discover(root), reporter=Mock(spec=Reporter))
    assert {p: acl.read(str(p)) for p in before} == before


def test_covered_edit_before_replay_refuses_native_rollback(tmp_path, acl, sid):
    """HI-03 on NTFS (fourth review): the grant is cut after writing the root DACL; another ACE is
    then added to the root, the grant kept. Recovery completes without adopting the edited DACL
    (no notice: the user has the access), an ordinary rollback refuses and keeps the edit, and
    --force restores every pre-grant DACL."""
    from unittest.mock import Mock

    from hermes_upgrade.engine import winacl
    from hermes_upgrade.engine.api import Reporter
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.recovery import ChangedPathError
    from hermes_upgrade.engine.runner import recover, rollback

    root = tmp_path / "home"
    before = _locked_tree(root, acl, sid)
    _cut_after_first_write(root, acl, sid)
    acl.write(str(root), acl.read(str(root)) + "(A;OICI;FR;;;WD)")
    edited = acl.read(str(root))
    show("covered root edit as Windows spells it", edited)
    assert winacl.covers(edited, sid, True, acl.resolve)
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result is not None and result.outcome == "completed"
    assert not [o for o in result.owed if o.kind == "acl-grant"]
    assert acl.read(str(root)) == edited
    with pytest.raises(ChangedPathError):
        rollback(discover(root), reporter=Mock(spec=Reporter))
    assert acl.read(str(root)) == edited
    rollback(discover(root), force=True, reporter=Mock(spec=Reporter))
    assert {p: acl.read(str(p)) for p in before} == before


def test_resumed_native_undo_refuses_an_incomplete_snapshot(tmp_path, acl, sid):
    """HI-02 on NTFS (fourth review): the rollback is cut after its UNDO_INTENT, before any DACL is
    restored; the snapshot then loses the root's pre-image. Recovery's resumed undo refuses
    before restoring anything and leaves the undo pending (no UNDO_DONE); with the snapshot whole
    again it completes and restores every pre-grant DACL."""
    import json
    from unittest.mock import Mock, patch

    from hermes_upgrade.engine import recovery
    from hermes_upgrade.engine.api import Reporter, UpgradeError
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import recover, rollback

    root = tmp_path / "home"
    before = _locked_tree(root, acl, sid)
    _grant_root(root, sid)
    granted = {p: acl.read(str(p)) for p in before}
    with patch.object(recovery, "inverse", side_effect=_Cut), pytest.raises(_Cut):
        rollback(discover(root), reporter=Mock(spec=Reporter))
    journal = root / ".upgrade" / "journal.jsonl"

    def undo_done():
        return any(json.loads(line)["type"] == "UNDO_DONE"
                   for line in journal.read_text(encoding="utf-8").splitlines())

    (snapshot,) = [p for p in (root / ".upgrade").rglob("*") if p.is_file() and "backup" in p.parts]
    whole = snapshot.read_bytes()
    data = json.loads(whole)
    del data["entries"]["."]
    snapshot.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(UpgradeError, match="incomplete ACL snapshot"):
        recover(discover(root), reporter=Mock(spec=Reporter))
    assert {p: acl.read(str(p)) for p in before} == granted and not undo_done()
    snapshot.write_bytes(whole)
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result is not None and result.outcome == "rolled-back" and undo_done()
    assert {p: acl.read(str(p)) for p in before} == before
