"""Tests for workspace + project-root resolution."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agent.lsp.workspace import (
    clear_cache,
    find_git_worktree,
    is_inside_workspace,
    nearest_root,
    normalize_path,
    resolve_workspace_for_file,
)


@pytest.fixture(autouse=True)
def _clear():
    clear_cache()
    yield
    clear_cache()


def test_find_git_worktree_finds_dotgit(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    sub = repo / "src" / "deep"
    sub.mkdir(parents=True)
    assert find_git_worktree(str(sub)) == str(repo)


def test_nearest_root_finds_first_marker(tmp_path: Path):
    root = tmp_path / "p"
    deep = root / "src" / "pkg"
    deep.mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    found = nearest_root(str(deep / "mod.py"), ["pyproject.toml"])
    assert found == str(root)


def test_nearest_root_skips_package_dirs(tmp_path: Path):
    # hermes_cli/setup.py is a module inside a package, not a project
    # marker; treating it as one spawned a second pyright per worktree.
    root = tmp_path / "p"
    pkg = root / "hermes_cli"
    pkg.mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "setup.py").write_text("", encoding="utf-8")
    found = nearest_root(str(pkg / "main.py"), ["pyproject.toml", "setup.py"])
    assert found == str(root)


def test_resolve_workspace_for_file_uses_cwd_first(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    file_path = repo / "x.py"
    file_path.write_text("", encoding="utf-8")
    # cwd is inside the repo
    monkeypatch.chdir(str(repo))
    root, gated = resolve_workspace_for_file(str(file_path))
    assert root == str(repo)
    assert gated is True


def test_resolve_workspace_for_file_survives_deleted_cwd(tmp_path: Path, monkeypatch):
    """A removed process cwd must read as "no anchor", not raise — the LSP
    workspace resolver runs inside a write tool and must never break a write
    that already landed on disk."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    file_path = repo / "x.py"
    file_path.write_text("")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.chdir(scratch)
    scratch.rmdir()
    with pytest.raises(OSError):
        os.getcwd()

    root, gated = resolve_workspace_for_file(str(file_path))

    assert root == str(repo)
    assert gated is True
    # The diagnostics path logs through eventlog; its cwd-relative shortener must
    # not raise either, or the write succeeds with diagnostics silently dropped.
    from agent.lsp.eventlog import _short_path

    assert _short_path(str(file_path)) == str(file_path)


@pytest.mark.platforms("linux")
def test_normalize_path_expands_tilde(monkeypatch):
    # expanduser keys off USERPROFILE on native Windows, HOME elsewhere —
    # set the var the running host actually consults (host-native rule:
    # never fake the platform).
    if sys.platform == "win32":
        monkeypatch.setenv("USERPROFILE", r"C:\Users\fakeuser")
        expected_base = r"C:\Users\fakeuser"
    else:
        monkeypatch.setenv("HOME", "/home/user")
        expected_base = "/home/user"
    p = normalize_path("~/x.py")
    assert p == os.path.abspath(os.path.join(expected_base, "x.py"))


def test_find_git_worktree_cache_is_capped(tmp_path: Path, monkeypatch):
    """The start-dir cache resets past _WORKSPACE_CACHE_CAP instead of growing per distinct dir touched."""
    import agent.lsp.workspace as ws

    monkeypatch.setattr(ws, "_WORKSPACE_CACHE_CAP", 4)
    for i in range(6):
        d = tmp_path / f"d{i}"
        d.mkdir()
        assert find_git_worktree(str(d)) is None
    assert len(ws._workspace_cache) <= 4


def _fake_home(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("USERPROFILE" if sys.platform == "win32" else "HOME", str(home))
    return home


def test_dotfiles_repo_at_home_never_anchors_a_server(tmp_path: Path, monkeypatch):
    """A git repo at $HOME (dotfiles) gated every file below it in, rooting pyright at $HOME."""
    home = _fake_home(tmp_path, monkeypatch)
    (home / ".git").mkdir()
    notes = home / "notes"
    notes.mkdir()
    draft = notes / "draft.py"
    draft.write_text("", encoding="utf-8")
    # Both anchors: the cwd inside the dotfiles repo, and the file's own worktree.
    assert resolve_workspace_for_file(str(draft), cwd=str(notes)) == (None, False)
    assert resolve_workspace_for_file(str(draft), cwd=str(tmp_path)) == (None, False)


def test_project_below_a_dotfiles_home_still_anchors(tmp_path: Path, monkeypatch):
    home = _fake_home(tmp_path, monkeypatch)
    (home / ".git").mkdir()
    app = home / "src" / "app"
    (app / ".git").mkdir(parents=True)
    mod = app / "mod.py"
    mod.write_text("", encoding="utf-8")
    assert resolve_workspace_for_file(str(mod), cwd=str(home)) == (str(app), True)
    assert resolve_workspace_for_file(str(mod), cwd=str(app)) == (str(app), True)


def test_git_tracked_hermes_root_never_anchors_a_server(tmp_path: Path, monkeypatch):
    """A git-tracked Hermes root is a config tree (skills, plugins, caches), not a project."""
    _fake_home(tmp_path, monkeypatch)
    hermes_root = tmp_path / "hermes-root"
    (hermes_root / ".git").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_root))
    skill = hermes_root / "skills" / "demo" / "scripts" / "run.py"
    skill.parent.mkdir(parents=True)
    skill.write_text("", encoding="utf-8")
    assert resolve_workspace_for_file(str(skill), cwd=str(hermes_root)) == (None, False)
    # A plugin checkout inside it is its own repo and still anchors.
    plugin = hermes_root / "plugins" / "demo"
    (plugin / ".git").mkdir(parents=True)
    entry = plugin / "__init__.py"
    entry.write_text("", encoding="utf-8")
    assert resolve_workspace_for_file(str(entry), cwd=str(hermes_root)) == (str(plugin), True)


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create a directory symlink here")


def test_hermes_root_reached_through_a_symlink_never_anchors_a_server(tmp_path: Path, monkeypatch):
    """The Hermes-root refusal compared spellings: a root reached through a symlink (``/opt/alias``
    for ``/opt/data``, macOS ``/tmp`` for ``/private/tmp``) anchored pyright there anyway."""
    _fake_home(tmp_path, monkeypatch)
    data = tmp_path / "data"
    (data / ".git").mkdir(parents=True)
    _symlink(tmp_path / "alias", data)
    skill = data / "skills" / "demo" / "run.py"
    skill.parent.mkdir(parents=True)
    skill.write_text("", encoding="utf-8")
    aliased = tmp_path / "alias" / "skills" / "demo" / "run.py"
    for hermes_home, path, cwd in ((data, aliased, tmp_path / "alias"), (tmp_path / "alias", skill, data)):
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        assert resolve_workspace_for_file(str(path), cwd=str(cwd)) == (None, False)


def test_dotfiles_repo_reached_through_a_symlinked_home_never_anchors_a_server(tmp_path: Path, monkeypatch):
    real_home = tmp_path / "real-home"
    (real_home / ".git").mkdir(parents=True)
    _symlink(tmp_path / "home", real_home)
    monkeypatch.setenv("USERPROFILE" if sys.platform == "win32" else "HOME", str(tmp_path / "home"))
    notes = real_home / "notes"
    notes.mkdir()
    draft = notes / "draft.py"
    draft.write_text("", encoding="utf-8")
    assert resolve_workspace_for_file(str(draft), cwd=str(notes)) == (None, False)
    # A project below it, under either spelling, still anchors.
    app = real_home / "src" / "app"
    (app / ".git").mkdir(parents=True)
    mod = app / "mod.py"
    mod.write_text("", encoding="utf-8")
    assert resolve_workspace_for_file(str(mod), cwd=str(app)) == (str(app), True)
