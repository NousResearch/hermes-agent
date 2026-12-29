"""A Curator snapshot must cover the exact files and bytes a refinement replaces."""

import hashlib

import pytest

from agent import curator_backup
from approval.refinement.backup import check_target, snapshot_targets
from hermes_constants import get_hermes_home


@pytest.mark.parametrize("relative", ["external/alpha/SKILL.md", "skills/alpha/references/.git/config",
                                      "skills/alpha/scripts/node_modules/lib.js"])
def test_uncovered_target_rejected_before_staging(relative):
    target = get_hermes_home() / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    with pytest.raises(ValueError, match="Curator snapshots"):
        check_target(target.parent, target)


@pytest.mark.platforms("posix")
def test_link_to_local_file_is_not_its_own_snapshot_member():
    root = get_hermes_home() / "skills" / "alpha"
    root.mkdir()
    target = root / "SKILL.md"
    (root / "source.md").write_bytes(b"old")
    target.symlink_to("source.md")
    with pytest.raises(ValueError, match="symlink"):
        check_target(root, target)


@pytest.mark.parametrize("problem", ["missing", "changed"])
def test_successful_snapshot_must_cover_every_staged_file(monkeypatch, problem):
    root = get_hermes_home() / "skills" / "category" / "alpha"
    other = root / "references" / "notes.md"
    other.parent.mkdir(parents=True)
    skill = root / "SKILL.md"
    skill.write_bytes(b"original")
    if problem == "changed":
        other.write_bytes(b"wrong")
    snapshot = curator_backup.snapshot_skills()
    assert snapshot is not None
    other.write_bytes(b"expected")
    monkeypatch.setattr(curator_backup, "snapshot_skills", lambda **kwargs: snapshot)
    with pytest.raises(RuntimeError, match="references/notes.md"):
        snapshot_targets({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (skill, other)})


def test_snapshot_restores_exact_bytes_of_mixed_case_targets():
    root = get_hermes_home() / "skills" / "category" / "Alpha"
    notes = root / "references" / "ReleaseNotes.md"
    notes.parent.mkdir(parents=True)
    before = {root / "SKILL.md": b"original", notes: b"\xef\xbb\xbfline one\r\nline two\r\n"}
    for path, content in before.items():
        path.write_bytes(content)
        check_target(root, path)
    snapshot = snapshot_targets({path.resolve(): hashlib.sha256(data).hexdigest() for path, data in before.items()})
    for path in before:
        path.write_bytes(b"modified")
    ok, message, _ = curator_backup.rollback(snapshot.name)
    assert ok, message
    assert {path: path.read_bytes() for path in before} == before
