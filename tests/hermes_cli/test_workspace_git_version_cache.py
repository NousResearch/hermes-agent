"""The workspace git version gate re-reads only the macOS /usr/bin/git shim, not a real binary there."""

import os
import shutil
import types

import pytest

from hermes_cli import _subprocess_compat as sc
from hermes_platform.resolver import git as git_resolver


@pytest.fixture
def stub_path_git(tmp_path, monkeypatch):
    """A git executable at the resolver's Apple stub path, plus a count of version reads."""
    git = tmp_path / "usr_bin" / "git"
    git.parent.mkdir()
    git.write_text("#!/bin/sh\nexit 0\n")
    git.chmod(0o755)
    monkeypatch.setattr(git_resolver, "APPLE_GIT_STUB", str(git))
    monkeypatch.setattr(git_resolver, "inspect_git", lambda env=None, **_: types.SimpleNamespace(executable=str(git)))
    reads = []
    monkeypatch.setattr(sc, "_read_git_version", lambda path, env: reads.append(path) or (2, 45, 2))
    monkeypatch.setattr(sc, "_GIT_VERSIONS", {})
    return str(git), reads


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_stub_path_off_macos_is_cached_like_any_binary(stub_path_git, monkeypatch, platform):
    git, reads = stub_path_git
    monkeypatch.setattr(sc.sys, "platform", platform)
    env = {"PATH": os.path.dirname(git)}
    assert sc._workspace_git(env) == (git, (2, 45, 2))
    assert sc._workspace_git(env) == (git, (2, 45, 2))
    assert reads == [git]


def test_stub_path_off_macos_rereads_after_binary_replaced(stub_path_git, monkeypatch):
    git, reads = stub_path_git
    monkeypatch.setattr(sc.sys, "platform", "linux")
    env = {"PATH": os.path.dirname(git)}
    sc._workspace_git(env)
    os.replace(shutil.copy(git, git + ".new"), git)  # new inode: a package upgrade swaps the file
    sc._workspace_git(env)
    assert reads == [git, git]


def test_macos_shim_is_reread_every_call(stub_path_git, monkeypatch):
    git, reads = stub_path_git
    monkeypatch.setattr(sc.sys, "platform", "darwin")
    env = {"PATH": os.path.dirname(git)}
    sc._workspace_git(env)
    sc._workspace_git(env)
    assert reads == [git, git]
    assert sc._GIT_VERSIONS == {}


def test_macos_developer_dir_shim_is_cached(stub_path_git, monkeypatch):
    git, reads = stub_path_git
    monkeypatch.setattr(sc.sys, "platform", "darwin")
    env = {"PATH": os.path.dirname(git), "DEVELOPER_DIR": "/Applications/Xcode.app/Contents/Developer"}
    sc._workspace_git(env)
    sc._workspace_git(env)
    assert reads == [git]
