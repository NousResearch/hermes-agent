"""What a dependency generation copies of a plugin member bound to its tree (#154442).

A plugin dir symlinked from a development checkout carried the checkout's git-ignored data
(notes, renders, nested submodules' runtime data) into every generation, and on APFS each copy
wrote new blocks instead of sharing them.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import pm.workspace as ws
import pm.workspace_members as ws_members


def _plugin(path: Path, dependency: str = "left-pad-py>=1,<2") -> Path:
    """A buildable plugin (it has a build backend), so its member is a copy of its tree: a
    metadata-only one is generated from its declared metadata alone and copies no files."""
    path.mkdir(parents=True)
    (path / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
        f'[project]\nname = "camofox"\nversion = "1.0"\ndependencies = ["{dependency}"]\n', encoding="utf-8")
    (path / "camofox.py").write_text("VALUE = 1\n", encoding="utf-8")
    return path


def _core(path: Path) -> Path:
    path.mkdir()
    (path / "pyproject.toml").write_text('[project]\nname = "core"\nversion = "1"\nrequires-python = ">=3.11"\n',
                                         encoding="utf-8")
    return path


def test_checkout_member_leaves_out_what_git_ignores(tmp_path):
    plugin = _plugin(tmp_path / "checkout")
    (plugin / ".gitignore").write_text("media/\n", encoding="utf-8")
    (plugin / "media").mkdir()
    (plugin / "media" / "render.bin").write_bytes(b"render")
    (plugin / "NOTES.md").write_text("untracked, not ignored\n", encoding="utf-8")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q"], cwd=plugin, env=env, check=True, timeout=60)
    subprocess.run(["git", "add", "pyproject.toml", "camofox.py", ".gitignore"], cwd=plugin, env=env, check=True,
                   timeout=60)
    stamp = ws.members_stamp([plugin])

    (plugin / "media" / "render.bin").write_bytes(b"another render")
    assert ws.members_stamp([plugin]) == stamp
    member = ws._workspace_member(plugin, tmp_path / "generation", identity=plugin)
    assert (member / "camofox.py").is_file() and (member / "NOTES.md").is_file()
    assert not (member / "media").exists()
    (plugin / "camofox.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert ws.members_stamp([plugin]) != stamp


@pytest.mark.platforms("posix")
def test_tracked_directory_replaced_by_a_link_leaves_its_target_intact(tmp_path):
    """The index still lists ``assets/model.bin`` after ``assets`` moves out and is linked back."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    plugin = _plugin(tmp_path / "plugin")
    (plugin / "assets").mkdir()
    (plugin / "assets" / "model.bin").write_bytes(b"model")
    subprocess.run(["git", "init", "-q"], cwd=plugin, env=env, check=True, timeout=60)
    subprocess.run(["git", "add", "-A"], cwd=plugin, env=env, check=True, timeout=60)
    external = tmp_path / "external"
    (plugin / "assets").rename(external)
    (plugin / "assets").symlink_to(external, target_is_directory=True)

    member = ws._workspace_member(plugin, tmp_path / "generation", identity=plugin)
    assert (external / "model.bin").read_bytes() == b"model"
    assert (member / "assets").is_symlink()


def _device_offset(path: Path) -> int:
    """Where the first byte of *path* lies on the device (``fcntl(F_LOG2PHYS_EXT)``)."""
    import fcntl

    descriptor = os.open(path, os.O_RDONLY)
    try:
        answer = fcntl.fcntl(descriptor, 65, struct.pack("=Iqq", 0, 1 << 20, 0))  # F_LOG2PHYS_EXT
    finally:
        os.close(descriptor)
    return struct.unpack("=Iqq", answer)[2]


_FS_IOC_FIEMAP = 0xC020660B  # _IOWR('f', 11, struct fiemap), linux/fs.h
_FIEMAP_FLAG_SYNC = 0x1
_FIEMAP_EXTENT_SHARED = 0x2000


def _first_extent(path: Path) -> tuple[int, int]:
    """The physical offset and the flags of the first extent of *path* (``ioctl(FS_IOC_FIEMAP)``)."""
    import fcntl

    header = struct.pack("=QQIIII", 0, 1 << 20, _FIEMAP_FLAG_SYNC, 0, 1, 0)  # room for one extent
    with open(path, "rb") as reader:
        answer = fcntl.ioctl(reader.fileno(), _FS_IOC_FIEMAP, header + bytes(56))
    _, physical, _, _, _, flags = struct.unpack_from("=QQQQQI", answer, 32)
    return physical, flags


@pytest.mark.platforms("linux")
def test_member_snapshot_shares_its_blocks_on_btrfs_and_xfs(tmp_path):
    """Run with ``--basetemp`` on a Btrfs or an XFS (reflink=1) mount; ext4 and tmpfs get a copy."""
    plugin = _plugin(tmp_path / "plugin")
    (plugin / "model.bin").write_bytes(os.urandom(1 << 20))

    member = ws._workspace_member(plugin, tmp_path / "generation", identity=plugin)
    assert (member / "model.bin").read_bytes() == (plugin / "model.bin").read_bytes()
    probe = tmp_path / "probe"
    if not ws_members._ficlone(plugin / "model.bin", probe):
        pytest.skip("the filesystem of tmp_path has no reflinks; the snapshot is a copy")
    source, snapshot = _first_extent(plugin / "model.bin"), _first_extent(member / "model.bin")
    assert snapshot[0] == source[0]
    assert snapshot[1] & _FIEMAP_EXTENT_SHARED


@pytest.mark.platforms("macos")
def test_member_snapshot_shares_its_blocks_on_apfs(tmp_path):
    plugin = _plugin(tmp_path / "plugin")
    (plugin / "model.bin").write_bytes(os.urandom(1 << 20))

    member = ws._workspace_member(plugin, tmp_path / "generation", identity=plugin)
    assert (member / "model.bin").read_bytes() == (plugin / "model.bin").read_bytes()
    assert _device_offset(member / "model.bin") == _device_offset(plugin / "model.bin")


def test_nested_git_submodule_does_not_copy_ignored_data(tmp_path):
    """A tracked submodule must use its own ignore rules, not an unfiltered directory walk."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(cwd, *args):
        subprocess.run(["git", *args], cwd=cwd, env=env, check=True,
                       capture_output=True, timeout=60)

    source = tmp_path / "nested-source"
    source.mkdir()
    (source / ".gitignore").write_text("media/\n", encoding="utf-8")
    (source / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    git(source, "init", "-q")
    git(source, "add", ".gitignore", "module.py")
    git(source, "-c", "user.name=Test", "-c", "user.email=test@example.com",
        "commit", "-qm", "initial")

    plugin = _plugin(tmp_path / "plugin")
    git(plugin, "init", "-q")
    git(plugin, "-c", "protocol.file.allow=always", "submodule", "add", "-q",
        str(source), "vendor/nested")
    ignored = plugin / "vendor" / "nested" / "media"
    ignored.mkdir()
    (ignored / "render.bin").write_bytes(b"before")
    stamp = ws.members_stamp([plugin])
    (ignored / "render.bin").write_bytes(b"after")
    assert ws.members_stamp([plugin]) == stamp

    member = ws._workspace_member(plugin, tmp_path / "generation", identity=plugin)
    assert (member / "vendor" / "nested" / "module.py").read_text() == "VALUE = 1\n"
    assert not (member / "vendor" / "nested" / "media").exists()
