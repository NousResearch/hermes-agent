"""``hermes doctor`` names cache-root dirs that no pruner covers once they are big enough."""
import os
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli.doctor_state import unpruned_cache_hogs
from hermes_constants import is_ntfs_junction, scratch_dir_usage_bytes
from hermes_constants_scratch import _tree_bytes, subtree_touch_state


def test_unpruned_cache_hogs_skips_pruned_dirs_and_small_entries(tmp_path):
    cache = tmp_path / "cache"
    for name in ("scratch", "terminal", "campaign-x", "web"):
        (cache / name).mkdir(parents=True)
        with open(cache / name / "blob", "wb") as fh:
            fh.truncate(2048)
            fh.write(b"x" * 2048)
    hogs = unpruned_cache_hogs(tmp_path, min_bytes=1024)
    assert {name for name, _ in hogs} == {"campaign-x", "web"}
    assert not unpruned_cache_hogs(tmp_path, min_bytes=1 << 20)
    assert all(size >= 2048 for _, size in hogs)


def test_is_ntfs_junction_is_false_off_a_mount_point(tmp_path: Path) -> None:
    # POSIX has no reparse tag. On Windows a real directory is not a junction either.
    assert is_ntfs_junction(tmp_path) is False
    assert is_ntfs_junction(tmp_path / "missing") is False


def _junction(link: Path, target: Path) -> None:
    command = str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe")
    result = subprocess.run(
        [command, "/d", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.platforms("windows")
def test_cache_size_walks_do_not_follow_ntfs_junctions(tmp_path: Path) -> None:
    """A pnpm project junction must not bill the install dir to cache/pnpm (#156487)."""
    cache = tmp_path / "cache"
    campaign = cache / "campaign"
    campaign.mkdir(parents=True)
    (campaign / "local.bin").write_bytes(b"a" * 100)

    install = tmp_path / "install"
    install.mkdir()
    (install / "huge.bin").write_bytes(b"b" * 8000)
    nested = campaign / "projects"
    before = _tree_bytes(campaign)
    _junction(nested, install)
    # The junction's own dirent is counted. The 8000-byte target is not.
    assert _tree_bytes(campaign) - before < 8000

    store = tmp_path / "store"
    store.mkdir()
    (store / "blob.bin").write_bytes(b"c" * 9000)
    root_link = cache / "pnpm"
    _junction(root_link, store)

    try:
        assert is_ntfs_junction(nested)
        assert is_ntfs_junction(root_link)
        assert scratch_dir_usage_bytes(campaign) == 100
        assert scratch_dir_usage_bytes(nested) == 0
        # A write through the junction must not keep the tree "active".
        time.sleep(0.3)
        (install / "huge.bin").write_bytes(b"b" * 8000)
        ancient = time.time() - 100_000
        os.utime(campaign, (ancient, ancient))
        os.utime(campaign / "local.bin", (ancient, ancient))
        cutoff = os.lstat(nested).st_mtime + 0.05
        assert (install / "huge.bin").stat().st_mtime > cutoff
        assert subtree_touch_state(campaign, cutoff) == "idle"
        hogs = dict(unpruned_cache_hogs(tmp_path, min_bytes=1000))
        # pnpm is itself a junction (skipped). campaign's 8000-byte target is
        # not counted, so 100 local bytes stay under the threshold.
        assert hogs == {}
    finally:
        nested.rmdir()
        root_link.rmdir()
