"""Tests for the per-profile Projects store (hermes_cli/projects_db)."""

from __future__ import annotations

import os
import subprocess

import pytest

from hermes_cli import projects_db as pdb


@pytest.fixture
def conn(tmp_path):
    c = pdb.connect(db_path=tmp_path / "projects.db")
    try:
        yield c
    finally:
        c.close()






def test_discovery_policy_change_clears_only_discovered_rows(conn):
    project_id = pdb.create_project(conn, name="Explicit", folders=["/www/explicit"])
    pdb.record_discovered_repos(
        conn, [("/www/scanned", "scanned")], policy_key="policy-a"
    )

    assert pdb.reconcile_discovered_repos_policy(conn, "policy-b") is True
    assert pdb.list_discovered_repos(conn) == []
    assert pdb.get_project(conn, project_id) is not None
    assert pdb.get_discovery_policy_key(conn) == "policy-b"






def test_create_get_list(conn):
    pid = pdb.create_project(conn, name="Hermes Agent", folders=["/tmp/hermes"])
    proj = pdb.get_project(conn, pid)

    assert proj is not None
    assert proj.slug == "hermes-agent"
    assert proj.name == "Hermes Agent"
    # First folder becomes primary.
    assert proj.primary_path == os.path.abspath("/tmp/hermes")
    assert [f.path for f in proj.folders] == [os.path.abspath("/tmp/hermes")]
    assert proj.folders[0].is_primary is True

    # Lookup by slug too.
    assert pdb.get_project(conn, "hermes-agent").id == pid
    assert len(pdb.list_projects(conn)) == 1












def test_project_for_path_skips_archived(conn):
    pid = pdb.create_project(conn, name="P", folders=["/www/app"])
    pdb.archive_project(conn, pid)

    assert pdb.project_for_path(conn, "/www/app/src") is None
    # Archived hidden from the default list but visible with include_archived.
    assert pdb.list_projects(conn) == []
    assert len(pdb.list_projects(conn, include_archived=True)) == 1

    pdb.restore_project(conn, pid)
    assert pdb.project_for_path(conn, "/www/app/src").id == pid


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8",
                   env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})


def test_linked_worktree_outside_the_folder_keeps_its_project(conn, tmp_path):
    """A worktree made anywhere (`git worktree add ../app-feature`) belongs to the main clone's project,
    a separate clone of the same remote never does, and removing the worktree leaves the project intact."""
    main = tmp_path / "app"
    main.mkdir()
    _git(main, "init", "-q", "-b", "main")
    _git(main, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty", "-m", "i")
    _git(main, "remote", "add", "origin", "https://example.invalid/team/app.git")
    (main / "pkg").mkdir()
    sibling = tmp_path / "app-feature"
    _git(main, "worktree", "add", "-q", "-b", "feature", str(sibling))
    fork = tmp_path / "app-fork"
    _git(tmp_path, "clone", "-q", str(main), str(fork))
    _git(fork, "remote", "set-url", "origin", "https://example.invalid/team/app.git")
    whole = pdb.create_project(conn, name="App", folders=[str(main)])
    sub = pdb.create_project(conn, name="Pkg", folders=[str(main / "pkg")])

    assert pdb.project_for_path(conn, str(sibling)).id == whole
    assert pdb.project_for_path(conn, str(sibling / "pkg" / "deep")).id == sub
    assert pdb.project_for_path(conn, str(fork)) is None
    assert pdb.project_for_path(conn, str(fork / "pkg")) is None

    _git(main, "worktree", "remove", str(sibling))
    assert pdb.project_for_path(conn, str(main)).id == whole
    assert pdb.project_for_path(conn, str(sibling)) is None


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("storage", [None, "metadata", "metadata/.git"])
def test_worktree_ownership_uses_checkout_depth_not_alias_or_git_storage(conn, tmp_path, storage):
    main = tmp_path / "app"
    (main / "pkg").mkdir(parents=True)
    alias = tmp_path / "a-much-longer-path-to-app"
    alias.symlink_to(main, target_is_directory=True)
    args = []
    if storage:
        (tmp_path / storage).parent.mkdir(exist_ok=True)
        args = ["--separate-git-dir", str(tmp_path / storage)]
        pdb.create_project(conn, name="Storage", folders=[str(tmp_path / "metadata")])
    _git(main, "init", "-q", "-b", "main", *args)
    _git(main, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty", "-m", "i")
    sibling = tmp_path / "feature"
    _git(main, "worktree", "add", "-q", "--detach", str(sibling))
    outer = pdb.create_project(conn, name="App", folders=[str(alias)])
    inner = pdb.create_project(conn, name="Pkg", folders=[str(main / "pkg")])

    assert pdb.project_for_path(conn, str(sibling)) == pdb.get_project(conn, outer)
    assert pdb.project_for_path(conn, str(sibling / "pkg" / "deep")) == pdb.get_project(conn, inner)
    explicit = pdb.create_project(conn, name="Feature", folders=[str(sibling)])
    assert pdb.project_for_path(conn, str(sibling / "pkg")) == pdb.get_project(conn, explicit)


def test_create_dedups_by_primary_path(conn):
    pid = pdb.create_project(conn, name="GeoTrace", folders=["/www/geotrace"])

    # Same folder again (any name): refused, existing project named in error.
    with pytest.raises(ValueError, match="already belongs to project 'geotrace'"):
        pdb.create_project(conn, name="GeoTrace", folders=["/www/geotrace"])
    with pytest.raises(ValueError, match="already belongs"):
        pdb.create_project(conn, name="Other Name", primary_path="/www/geotrace")

    # Trailing-separator spelling of the same folder is still a duplicate.
    with pytest.raises(ValueError, match="already belongs"):
        pdb.create_project(conn, name="GeoTrace", primary_path="/www/geotrace/")

    # Deliberate duplicates stay possible.
    dup = pdb.create_project(
        conn, name="GeoTrace", folders=["/www/geotrace"], allow_duplicate_path=True
    )
    assert dup != pid
    assert len(pdb.list_projects(conn)) == 2


def test_create_dedup_ignores_archived_and_other_paths(conn):
    pid = pdb.create_project(conn, name="App", folders=["/www/app"])
    pdb.archive_project(conn, pid)

    # Archived project no longer blocks the path.
    fresh = pdb.create_project(conn, name="App", folders=["/www/app"])
    assert fresh != pid

    # Different folder is never a collision; folder-less projects don't match.
    pdb.create_project(conn, name="Elsewhere", folders=["/www/other"])
    pdb.create_project(conn, name="No Folder")


def test_find_by_primary_path(conn):
    pid = pdb.create_project(conn, name="App", folders=["/www/app"])

    assert pdb.find_by_primary_path(conn, "/www/app").id == pid
    assert pdb.find_by_primary_path(conn, "/www/app/").id == pid
    assert pdb.find_by_primary_path(conn, "/www/nope") is None
    assert pdb.find_by_primary_path(conn, "") is None






def test_per_profile_isolation(tmp_path):
    # Two distinct DB paths stand in for two profiles' HERMES_HOME.
    a = pdb.connect(db_path=tmp_path / "a" / "projects.db")
    b = pdb.connect(db_path=tmp_path / "b" / "projects.db")
    try:
        pdb.create_project(a, name="Only In A", folders=["/a"])
        pdb.record_discovered_repos(a, [("/a/scanned", "scanned")])

        assert [p.slug for p in pdb.list_projects(a)] == ["only-in-a"]
        assert pdb.list_projects(b) == []
        assert [row["root"] for row in pdb.list_discovered_repos(a)] == [
            os.path.abspath("/a/scanned")
        ]
        assert pdb.list_discovered_repos(b) == []
    finally:
        a.close()
        b.close()


def test_windows_host_keeps_posix_absolute_folder_verbatim(conn, monkeypatch):
    # A POSIX path names the remote backend's filesystem; resolving it against the
    # Windows host's current drive would store a folder that exists nowhere (#140204).
    monkeypatch.setattr(os, "name", "nt")
    pid = pdb.create_project(conn, name="Remote", folders=["/home/hiro/works/readouble2027"])
    proj = pdb.get_project(conn, pid)

    assert proj.primary_path == "/home/hiro/works/readouble2027"
    assert [f.path for f in proj.folders] == ["/home/hiro/works/readouble2027"]
    assert pdb.find_by_primary_path(conn, "/home/hiro/works/readouble2027").id == pid
    assert pdb.project_for_path(conn, "/home/hiro/works/readouble2027/sub").id == pid


def test_windows_host_normalizes_posix_path_separators(monkeypatch):
    monkeypatch.setattr(os, "name", "nt")

    assert pdb._normalize_path("//home//hiro//works//x//") == "/home/hiro/works/x"
    assert pdb._normalize_path("/") == "/"
    assert pdb._normalize_path("  /home/x  ") == "/home/x"


def test_posix_host_path_normalization_unchanged():
    # On a POSIX host the drive-resolution hazard does not exist; abspath still applies.
    assert pdb._normalize_path("/tmp/hermes") == os.path.abspath("/tmp/hermes")
    assert pdb._normalize_path("/tmp/hermes/") == os.path.abspath("/tmp/hermes")


