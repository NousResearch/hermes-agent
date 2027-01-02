"""Tests for the per-profile Projects store (hermes_cli/projects_db)."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import threading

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


def _host(tmp_path, monkeypatch):
    """A Hermes root with live ``work`` and ``ops`` profile homes (config markers included)."""
    root = tmp_path / "host"
    for name in ("work", "ops"):
        home = root / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n")
    (root / "config.yaml").write_text("{}\n")
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


def test_shared_projects_root_and_standalone_isolation(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    assert pdb.shared_projects_root(root) == (root, "default")
    assert pdb.shared_projects_root(root / "profiles" / "work") == (root, "work")

    solo = tmp_path / "solo"
    solo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(solo))
    assert pdb.shared_projects_root() == (solo, "default")
    assert pdb.projects_db_path() == solo / "projects.db"
    with pdb.connect_closing() as conn:
        pdb.create_project(conn, name="Solo", folders=["/solo"])
    assert (solo / "projects.db").is_file()
    assert not (root / "projects.db").exists()


def test_profile_discovery_does_not_clear_another_scan(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        pdb.record_discovered_repos(conn, [(str(root), "root")], policy_key="first")
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    with pdb.connect_closing() as conn:
        pdb.reconcile_discovered_repos_policy(conn, "second")
    monkeypatch.setenv("HERMES_HOME", str(root))
    with pdb.connect_closing() as conn:
        assert [r["label"] for r in pdb.list_discovered_repos(conn)] == ["root"]

def test_named_profiles_share_one_host_store(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Shared", folders=["/shared"], agents=["work", "ops"])
    assert (root / "projects.db").is_file()
    assert not (root / "profiles" / "work" / "projects.db").exists()

    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "ops"))
    with pdb.connect_closing() as conn:
        assert [p.id for p in pdb.list_projects(conn)] == [pid]
        assert pdb.get_project(conn, pid).agents == ["ops", "work"]


def test_legacy_profile_db_migrates_preserving_ids_and_dedupes_slugs(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(root))
    legacy_ids = {}
    for name in ("work", "ops"):
        with pdb.connect_closing(db_path=root / "profiles" / name / "projects.db") as legacy:
            pid = pdb.create_project(legacy, name=f"{name.title()} App", slug="app", folders=[f"/{name}"])
            pdb.set_active(legacy, pid)
            legacy_ids[name] = pid

    shared = root / "projects.db"
    for name in ("work", "ops"):
        with pdb.connect_closing(db_path=shared, profile=name) as conn:
            assert pdb.get_project(conn, legacy_ids[name], profile=name) is not None

    with pdb.connect_closing(db_path=shared) as conn:
        work = pdb.get_project(conn, legacy_ids["work"], profile="work")
        ops = pdb.get_project(conn, legacy_ids["ops"], profile="ops")
        assert (work.id, ops.id) == (legacy_ids["work"], legacy_ids["ops"])
        assert work.slug == "app"
        assert ops.slug == "app-ops"
        assert pdb.get_active_id(conn, profile="work") == legacy_ids["work"]
        assert pdb.get_active_id(conn, profile="ops") == legacy_ids["ops"]

    # The migration is non-destructive: both old files stay, readable by their profile.
    assert (root / "profiles" / "work" / "projects.db").is_file()
    assert (root / "profiles" / "ops" / "projects.db").is_file()
    assert pdb.is_active_project_id(root / "profiles" / "work", legacy_ids["work"])
    assert pdb.is_active_project_id(root / "profiles" / "ops", legacy_ids["ops"])


def test_set_project_agents_shares_and_unshares(tmp_path, monkeypatch):
    _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Share", folders=["/share"])
        assert pdb.get_project(conn, pid).agents == ["default"]

        shared = pdb.set_project_agents(conn, pid, ["default", "Work"])
        assert shared.agents == ["default", "work"]

        pdb.set_active(conn, pid, profile="work")
        assert pdb.get_active_id(conn, profile="work") == pid
        unshared = pdb.set_project_agents(conn, pid, ["default"])
        assert unshared.agents == ["default"]
        assert pdb.get_active_id(conn, profile="work") is None
        assert pdb.get_project(conn, pid, profile="work") is None
        assert pdb.get_project(conn, pid, profile="default") is not None

        with pytest.raises(ValueError):
            pdb.set_project_agents(conn, pid, [])


def test_active_pointer_is_per_profile_with_legacy_mirror(tmp_path, monkeypatch):
    _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        first = pdb.create_project(conn, name="First", folders=["/first"], agents=["default", "work"])
        second = pdb.create_project(conn, name="Second", folders=["/second"], agents=["default", "work"])
        pdb.set_active(conn, first, profile="default")
        pdb.set_active(conn, second, profile="work")

        assert pdb.get_active_id(conn) == first
        assert pdb.get_active_id(conn, profile="work") == second
        assert pdb._get_meta(conn, pdb._ACTIVE_META_KEY) == first  # legacy readers see default
        assert pdb.is_active_project_id(pdb.shared_projects_root()[0], first)


def test_is_active_project_id_only_for_attached_agents(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Attached", folders=["/attached"], agents=["default", "work"])
        assert pdb.is_active_project_id(root, pid)
        assert pdb.is_active_project_id(root / "profiles" / "work", pid)

        pdb.set_project_agents(conn, pid, ["default"])
        assert pdb.is_active_project_id(root, pid)
        assert not pdb.is_active_project_id(root / "profiles" / "work", pid)


def test_clone_default_does_not_attach_unrelated_projects(tmp_path, monkeypatch):
    _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Ops", profile="ops")
        original = pdb.create_project(conn, name="Mine")
        pdb.set_active(conn, original)
    clone = pdb.profiles.create_profile("copycat", clone_from="default", clone_all=True, no_alias=True)
    monkeypatch.setenv("HERMES_HOME", str(clone))
    with pdb.connect_closing() as conn:
        assert pdb.get_project(conn, pid) is None
        copied = pdb.get_project(conn, pdb.get_active_id(conn))
        assert copied is not None and copied.name == "Mine" and copied.id != original

def test_profile_rename_and_delete_clean_shared_membership(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        shared_pid = pdb.create_project(
            conn, name="Shared", folders=["/one"], agents=["work", "ops"], profile="work")
        solo_pid = pdb.create_project(conn, name="Solo", folders=["/two"], agents=["work"], profile="work")
        pdb.set_active(conn, solo_pid, profile="work")

    (root / "profiles" / "renamed").mkdir()
    pdb.rename_profile_agents("work", "renamed")

    with pdb.connect_closing() as conn:
        assert pdb.get_project(conn, shared_pid, profile="renamed") is not None
        assert pdb.get_project(conn, shared_pid, profile="ops") is not None
        assert pdb.get_project(conn, solo_pid, profile="renamed") is not None
        assert pdb.get_active_id(conn, profile="renamed") == solo_pid
        assert pdb.get_project(conn, shared_pid, profile="work") is None

    pdb.detach_profile("renamed")

    with pdb.connect_closing() as conn:
        # The project another agent still uses survives; the renamed agent's own one does not.
        assert pdb.get_project(conn, shared_pid, profile="ops") is not None
        assert pdb.get_project(conn, solo_pid, profile="ops") is None
        assert conn.execute("SELECT 1 FROM projects WHERE id = ?", (solo_pid,)).fetchone() is None
        assert pdb.get_active_id(conn, profile="renamed") is None


def test_board_picker_before_first_shared_open(tmp_path, monkeypatch):
    import sqlite3

    root = _host(tmp_path, monkeypatch)
    with sqlite3.connect(root / "projects.db") as conn:
        conn.executescript(
            "CREATE TABLE projects(id, slug, name, primary_path, archived, created_at);"
            "INSERT INTO projects VALUES ('p_one', 'one', 'One', NULL, 0, 1);"
        )
    conn.close()
    assert pdb.get_profile_project("default", "p_one") is not None
    assert pdb.get_profile_project("work", "p_one") is None


def test_open_project_row_does_not_leak_default_into_unmigrated_named_profile(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        default_id = pdb.create_project(conn, name="Default", folders=["/default"])

    legacy_path = root / "profiles" / "work" / "projects.db"
    with pdb.connect_closing(db_path=legacy_path) as legacy:
        work_id = pdb.create_project(legacy, name="Work", folders=["/work"])

    assert pdb.is_active_project_id(root / "profiles" / "work", work_id)
    assert not pdb.is_active_project_id(root / "profiles" / "work", default_id)


def test_open_project_row_skips_pre_sharing_shared_store_for_named_profile(tmp_path, monkeypatch):
    import sqlite3

    root = _host(tmp_path, monkeypatch)
    shared = root / "projects.db"
    conn = sqlite3.connect(shared)
    conn.executescript(
        "CREATE TABLE projects (id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL, "
        "description TEXT, icon TEXT, color TEXT, board_slug TEXT, primary_path TEXT, "
        "created_at INTEGER NOT NULL, archived INTEGER NOT NULL DEFAULT 0);"
        "INSERT INTO projects VALUES ('p_default', 'default', 'Default', NULL, NULL, NULL, NULL, NULL, 1, 0);"
    )
    conn.commit()
    conn.close()
    legacy_path = root / "profiles" / "work" / "projects.db"
    with pdb.connect_closing(db_path=legacy_path) as legacy:
        work_id = pdb.create_project(legacy, name="Work", folders=["/work"])

    assert pdb.is_active_project_id(root / "profiles" / "work", work_id)
    assert not pdb.is_active_project_id(root / "profiles" / "work", "p_default")


def test_rename_does_not_reimport_stale_legacy_projects(tmp_path, monkeypatch):
    root = _host(tmp_path, monkeypatch)
    legacy = root / "profiles" / "work" / "projects.db"
    with pdb.connect_closing(db_path=legacy) as conn:
        pdb.create_project(conn, name="Original", folders=["/orig"])
    with pdb.connect_closing(db_path=root / "projects.db", profile="work"):
        pass
    # A stale row lands in the renamed profile's legacy file after the old one was migrated.
    relocated = root / "profiles" / "renamed" / "projects.db"
    relocated.parent.mkdir(parents=True, exist_ok=True)
    with pdb.connect_closing(db_path=relocated) as legacy_new:
        stale_id = pdb.create_project(legacy_new, name="Stale", folders=["/stale"])
    pdb.rename_profile_agents("work", "renamed")
    with pdb.connect_closing(db_path=root / "projects.db") as conn:
        assert conn.execute("SELECT 1 FROM projects WHERE id = ?", (stale_id,)).fetchone() is None


def test_create_project_requires_the_creating_agent_and_checks_every_attached_path(tmp_path, monkeypatch):
    _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        with pytest.raises(ValueError, match="creating agent"):
            pdb.create_project(conn, name="Missing caller", agents=["ops"])

        pdb.create_project(conn, name="Ops", folders=["/same"], agents=["ops"], profile="ops")
        with pytest.raises(ValueError, match="already belongs"):
            pdb.create_project(conn, name="Duplicate", folders=["/same"], agents=["default", "ops"])


def test_mutators_require_profile_attachment(tmp_path, monkeypatch):
    _host(tmp_path, monkeypatch)
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Ops only", folders=["/ops"], agents=["ops"], profile="ops")

        assert pdb.update_project(conn, pid, name="Nope") is False
        assert pdb.update_project(conn, pid, name="Yes", profile="ops") is True
        assert pdb.remove_folder(conn, pid, "/missing") is False
        assert pdb.set_primary(conn, pid, "/missing") is False
        assert pdb.archive_project(conn, pid) is False
        assert pdb.restore_project(conn, pid) is False
        assert pdb.delete_project(conn, pid) is False

        with pytest.raises(ValueError):
            pdb.set_active(conn, pid)
        with pytest.raises(ValueError):
            pdb.set_project_agents(conn, pid, ["default", "ops"])


def test_open_empty_store_takes_no_write_transaction(tmp_path, monkeypatch):
    from hermes_cli import projects_db as pdb_mod

    def _explode(_conn):
        raise AssertionError("read-only open must not take a write transaction")

    monkeypatch.setattr(pdb_mod, "write_txn", _explode)
    conn = pdb_mod.connect(db_path=tmp_path / "empty" / "projects.db")
    conn.close()


def test_concurrent_first_connect_does_not_race_wal_initialization(tmp_path):
    """Fresh stores must initialize cleanly even when desktop workers open them together."""
    db_path = tmp_path / "projects.db"
    barrier = threading.Barrier(12)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=5)
            with pdb.connect_closing(db_path) as db:
                db.execute("SELECT 1 FROM projects").fetchone()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []


def test_connect_reinitializes_replaced_database(tmp_path):
    """Replacing projects.db in-process must not leave its schema cache stale."""
    db_path = tmp_path / "projects.db"
    with pdb.connect_closing(db_path):
        pass

    replacement = tmp_path / "legacy-projects.db"
    legacy = sqlite3.connect(str(replacement))
    try:
        legacy.execute(
            "CREATE TABLE projects ("
            "id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL, "
            "description TEXT, created_at INTEGER NOT NULL, "
            "archived INTEGER NOT NULL DEFAULT 0)"
        )
        legacy.commit()
    finally:
        legacy.close()
    os.replace(replacement, db_path)

    with pdb.connect_closing(db_path) as db:
        project_id = pdb.create_project(
            db,
            name="Recovered",
            icon="folder",
            color="#2f855a",
            board_slug="work",
            primary_path="/tmp/recovered",
        )
        project = pdb.get_project(db, project_id)

    assert project is not None
    assert project.icon == "folder"
    assert project.board_slug == "work"
