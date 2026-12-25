"""Sync-back destinations stay inside the mapped host directory.

The upload walk never follows a symlinked directory or file, so a link between a mapped directory
and a sync-back destination was never part of the synced tree; sync-back must not write through it.
"""

import io
import tarfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from terminal_backends.file_sync import FileSyncManager, SyncEntry, _sha256_file

REMOTE_SKILLS = "/root/.hermes/skills"


def _download_fn(files: dict[str, bytes]):
    def download(dest: Path):
        with tarfile.open(dest, "w") as tar:
            for name, content in files.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return download


def _manager(mapping: list[SyncEntry], files: dict[str, bytes] | None = None) -> FileSyncManager:
    mgr = FileSyncManager(
        get_files_fn=lambda: mapping, upload_fn=MagicMock(), delete_fn=MagicMock(),
        bulk_download_fn=_download_fn(files or {}))
    for entry in mapping:
        mgr._pushed_hashes[entry.remote_path] = _sha256_file(entry.host_path)
    return mgr


@pytest.fixture()
def skills_tree(tmp_path):
    """A mapped skills dir with one pushed file, plus a directory outside it."""
    skills = tmp_path / "home" / "skills"
    skills.mkdir(parents=True)
    (skills / "a.md").write_bytes(b"pushed")
    outside = tmp_path / "outside"
    outside.mkdir()
    return skills, outside, [SyncEntry(str(skills / "a.md"), f"{REMOTE_SKILLS}/a.md")]


def _symlink(link: Path, target: Path, *, is_dir: bool):
    try:
        link.symlink_to(target, target_is_directory=is_dir)
    except OSError:
        pytest.skip("symlinks are unavailable on this host")


def test_symlinked_subdir_is_not_written_through(skills_tree):
    skills, outside, mapping = skills_tree
    _symlink(skills / "linked", outside, is_dir=True)
    mgr = _manager(mapping, {
        "root/.hermes/skills/linked/marker.txt": b"remote",
        "root/.hermes/skills/linked/deeper/marker.txt": b"remote",
        "root/.hermes/skills/nested/new.md": b"nested",
    })

    mgr.sync_back(hermes_home=skills.parent)

    assert list(outside.iterdir()) == []
    assert (skills / "nested" / "new.md").read_bytes() == b"nested"


def test_symlinked_destination_file_is_not_written_through(skills_tree):
    skills, outside, mapping = skills_tree
    outside_file = outside / "notes.txt"
    outside_file.write_bytes(b"host")
    _symlink(skills / "notes.txt", outside_file, is_dir=False)
    mgr = _manager(mapping, {"root/.hermes/skills/notes.txt": b"remote"})

    mgr.sync_back(hermes_home=skills.parent)

    assert outside_file.read_bytes() == b"host"


def test_mapped_dir_reached_through_a_symlink_still_receives_writes(tmp_path):
    real = tmp_path / "real-skills"
    real.mkdir()
    (real / "a.md").write_bytes(b"pushed")
    skills = tmp_path / "home" / "skills"
    skills.parent.mkdir()
    _symlink(skills, real, is_dir=True)
    mgr = _manager([SyncEntry(str(skills / "a.md"), f"{REMOTE_SKILLS}/a.md")], {
        "root/.hermes/skills/a.md": b"changed",
        "root/.hermes/skills/sub/new.md": b"new",
    })

    mgr.sync_back(hermes_home=skills.parent)

    assert (real / "a.md").read_bytes() == b"changed"
    assert (real / "sub" / "new.md").read_bytes() == b"new"


def test_existing_directory_at_destination_is_left_alone(skills_tree):
    skills, _outside, mapping = skills_tree
    (skills / "notes").mkdir()
    mgr = _manager(mapping, {
        "root/.hermes/skills/notes": b"remote",
        "root/.hermes/skills/nested/new.md": b"nested",
    })

    mgr.sync_back(hermes_home=skills.parent)

    assert list((skills / "notes").iterdir()) == []
    assert (skills / "nested" / "new.md").read_bytes() == b"nested"


def test_parent_components_are_refused(skills_tree, tmp_path):
    skills, outside, mapping = skills_tree
    staged = tmp_path / "staged.txt"
    staged.write_bytes(b"remote")
    mgr = _manager(mapping)

    applied = mgr._apply_staged_file(
        str(staged), f"{REMOTE_SKILLS}/x/../../../outside/marker.txt", mapping, set(), frozenset({skills}))

    assert applied == 0
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("remote_has_it", [True, False])
def test_each_profile_keeps_its_own_records_beside_the_skills(skills_tree, remote_has_it):
    """Remote homes can be shared: another profile's records there are not taken over, and ours are not sent.
    A skill created on the remote still arrives, also when only records sit directly in the skill root."""
    skills, _outside, _mapping = skills_tree
    (skills / ".usage.json").write_bytes(b"mine")
    (skills / "tool").mkdir()
    (skills / "tool" / ".env.example").write_bytes(b"part of a skill")
    mapping = [SyncEntry(str(skills / rel), f"{REMOTE_SKILLS}/{rel}", rel) for rel in (".usage.json", "tool/.env.example")]
    remote = {"root/.hermes/skills/brand-new/SKILL.md": b"# new"}
    if remote_has_it:
        remote |= {f"root/.hermes/skills/{name}": b"theirs" for name in (".usage.json", ".curator_ledger.jsonl")}
    mgr = _manager([], remote)
    mgr._get_files_fn = lambda: mapping

    mgr.sync(force=True)
    mgr.sync_back(hermes_home=skills.parent)

    assert [call.args[1] for call in mgr._upload_fn.call_args_list] == [f"{REMOTE_SKILLS}/tool/.env.example"]
    assert (skills / ".usage.json").read_bytes() == b"mine"
    assert not (skills / ".curator_ledger.jsonl").exists()
    assert (skills / "brand-new" / "SKILL.md").read_bytes() == b"# new"


@pytest.mark.parametrize("first_sync", ["only records", "upload failed"])
def test_a_session_that_uploaded_nothing_says_so_instead_of_losing_new_skills_quietly(skills_tree, caplog, first_sync):
    """With nothing uploaded, a remote file cannot be told from another profile's, so none is taken over."""
    skills, _outside, mapping = skills_tree
    (skills / ".usage.json").write_bytes(b"mine")
    files = [SyncEntry(str(skills / ".usage.json"), f"{REMOTE_SKILLS}/.usage.json", ".usage.json")]
    remote = {}
    mgr = _manager([])
    mgr._get_files_fn = lambda: files
    mgr._bulk_download_fn = lambda dest: _download_fn(remote)(dest)
    if first_sync == "upload failed":
        files += mapping
        mgr._upload_fn.side_effect = OSError("no connection")
    mgr.sync(force=True)
    remote["root/.hermes/skills/brand-new/SKILL.md"] = b"# new"
    caplog.clear()

    mgr.sync_back(hermes_home=skills.parent)

    assert not (skills / "brand-new").exists()
    assert ("copy skills made there by hand" in caplog.text) == (first_sync == "only records")
