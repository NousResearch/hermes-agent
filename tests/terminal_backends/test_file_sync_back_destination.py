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
    _skills, outside, mapping = skills_tree
    staged = tmp_path / "staged.txt"
    staged.write_bytes(b"remote")
    mgr = _manager(mapping)
    lookup = mgr._index_sync_back_mapping(mapping, set())

    applied = mgr._apply_staged_file(
        str(staged), f"{REMOTE_SKILLS}/x/../../../outside/marker.txt", lookup, set())

    assert applied == 0
    assert list(outside.iterdir()) == []
