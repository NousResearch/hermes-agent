"""Tests for the projects.* JSON-RPC methods on the tui_gateway server."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence.conversation.sessions import NewSession
from tests.fixtures.storage_holder import holder_type, raw_holder, while_writer_mutex_held
from tui_gateway import server


def _make_profile(name: str) -> None:
    from hermes_constants import get_hermes_home
    home = get_hermes_home() / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")


def _call(method, params=None):
    handler = server._methods[method]
    resp = handler(1, params or {})
    assert "error" not in resp, resp.get("error")
    return resp["result"]


@pytest.fixture(autouse=True)
def _fast_git_probe(monkeypatch):
    """Replace real git subprocess probes with a cheap .git-directory check.

    The record/discover RPC paths probe every distinct session cwd in the DB
    with a real ``git`` subprocess; on a warm session DB that made single
    tests take 10-80s. Behavior under test (policy gating, cache merging,
    ranking) only needs root resolution, not real git.
    """
    from tui_gateway import git_probe

    git_probe.invalidate()

    def _fake_run_git(cwd, *_a):
        d = str(cwd)
        while d and d not in ("/", os.path.dirname(d)):
            if os.path.isdir(os.path.join(d, ".git")):
                return d
            d = os.path.dirname(d)
        return ""

    monkeypatch.setattr(git_probe, "run_git", _fake_run_git)
    yield
    git_probe.invalidate()






def test_repo_root_cache_does_not_freeze_a_not_yet_repo(monkeypatch):
    # We `git init` a new project's folder on first worktree; the cache must not
    # have frozen the pre-init "" result, or the main lane mislabels by basename.
    # Negative results are TTL-cached; TTL=0 here makes them expire immediately so
    # this verifies the "never permanently frozen" contract directly.
    from tui_gateway import git_probe

    monkeypatch.setattr(git_probe, "_NEG_TTL", 0)
    cwd = "/tmp/baby pics"
    git_probe.invalidate()
    state = {"root": ""}  # flips once the folder becomes a repo
    monkeypatch.setattr(git_probe, "run_git", lambda c, *a: state["root"] if c == cwd else "")

    assert git_probe.repo_root(cwd) == ""  # pre-init: not a repo (expires at once)

    state["root"] = cwd  # `git init` happened
    assert git_probe.repo_root(cwd) == cwd  # re-probed, not frozen
    assert git_probe.repo_root(cwd) == cwd  # now cached












def test_create_list_roundtrip(tmp_path):
    created = _call("projects.create", {"name": "Demo", "folders": [str(tmp_path)], "use": True})
    assert created["project"]["slug"] == "demo"

    listing = _call("projects.list")
    assert [p["slug"] for p in listing["projects"]] == ["demo"]
    assert listing["active_id"] == created["project"]["id"]


def test_managed_project_folders_lifecycle(tmp_path):
    from hermes_constants import get_hermes_home
    from hermes_cli import projects_db

    home = get_hermes_home()
    assert _call("projects.create", {"name": "Folderless"})["project"]["primary_path"] is None
    assert not (home / "workspaces").exists()
    (home / "config.yaml").write_text("projects:\n  auto_create_folders: true\n", encoding="utf-8")

    first, second = [
        _call("projects.create", {"name": "Same Name"})["project"] for _ in range(2)
    ]
    for project in (first, second):
        folder = home / "workspaces" / project["id"]
        assert folder.is_dir()
        assert project["primary_path"] == str(folder)
        assert project["folders"][0]["path"] == str(folder)
        assert project["folders"][0]["is_primary"]
        (folder / "report.txt").write_text(project["id"], encoding="utf-8")
    assert first["primary_path"] != second["primary_path"]

    chosen = _call("projects.create", {"name": "Explicit", "folders": [str(tmp_path)]})["project"]
    assert chosen["primary_path"] == str(tmp_path)

    folder = Path(first["primary_path"])
    updated = _call("projects.update", {"id": first["id"], "name": "Renamed"})["project"]
    assert updated["primary_path"] == str(folder)
    with projects_db.connect_closing() as conn:
        assert projects_db.get_project(conn, first["id"]).primary_path == str(folder)
    _call("projects.delete", {"id": first["id"]})
    assert (folder / "report.txt").read_text() == first["id"]
    assert (Path(second["primary_path"]) / "report.txt").read_text() == second["id"]


def test_managed_project_folders_are_per_profile(monkeypatch, tmp_path):
    root = tmp_path / "root"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)
    (worker / "config.yaml").write_text("projects:\n  auto_create_folders: true\n", encoding="utf-8")
    _bind_profiles(monkeypatch, tmp_path, {"default": root, "worker": worker})
    with _serving_launch_profile(root):
        default = _call("projects.create", {"name": "Default"})["project"]
        opt_in = _call("projects.create", {"name": "Worker", "profile": "worker"})["project"]
    assert default["primary_path"] is None
    assert opt_in["primary_path"] == str(worker / "workspaces" / opt_in["id"])
    assert Path(opt_in["primary_path"]).is_dir()


def test_create_with_agents_and_set_agents(tmp_path):
    _make_profile("worker")
    created = _call(
        "projects.create",
        {"name": "Shared", "folders": [str(tmp_path)], "agents": ["default", "worker"]},
    )
    project = created["project"]
    assert project["agents"] == ["default", "worker"]

    updated = _call("projects.set_agents", {"id": project["id"], "agents": ["default"]})
    assert updated["project"]["agents"] == ["default"]

    for invalid in ([], "worker", ["ghost"]):
        refused = server._methods["projects.set_agents"](1, {"id": project["id"], "agents": invalid})
        assert refused["error"]["code"] == 5063



def test_add_folder_and_for_cwd(tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    pid = _call("projects.create", {"name": "Repo", "folders": [str(folder)]})["project"]["id"]

    nested = folder / "src"
    nested.mkdir()
    resolved = _call("projects.for_cwd", {"cwd": str(nested)})
    assert resolved["project"]["id"] == pid
    # branch key is present (empty string when not a git repo).
    assert "branch" in resolved


def test_project_info_for_cwd_returns_status_payload(tmp_path):
    # The status-surface resolver returns the owning project's identity for a
    # nested cwd — the shape the TUI status label + /status read.
    folder = tmp_path / "repo"
    folder.mkdir()
    created = _call("projects.create", {"name": "Repo", "folders": [str(folder)]})["project"]

    nested = folder / "src"
    nested.mkdir()

    assert server._project_info_for_cwd(str(nested)) == {
        "id": created["id"],
        "slug": "repo",
        "name": "Repo",
        "primary_path": str(folder),
    }


def test_session_info_carries_project_for_owned_cwd(tmp_path):
    # session.info threads the resolved project through so the desktop/TUI can
    # name the workspace without a second round-trip.
    folder = tmp_path / "proj"
    folder.mkdir()
    _call("projects.create", {"name": "Proj", "folders": [str(folder)]})

    info = server._session_info(None, {"cwd": str(folder), "session_key": "s1"})
    assert info["project"] == {
        "id": info["project"]["id"],
        "slug": "proj",
        "name": "Proj",
        "primary_path": str(folder),
    }
    assert info["project"]["name"] == "Proj"


def test_update_and_archive(tmp_path):
    pid = _call("projects.create", {"name": "Orig", "folders": [str(tmp_path)]})["project"]["id"]

    updated = _call("projects.update", {"id": pid, "name": "Renamed"})
    assert updated["project"]["name"] == "Renamed"

    payload = _call("projects.archive", {"id": pid})
    assert all(p["id"] != pid or p["archived"] for p in payload["projects"])


def test_get_unknown_returns_error():
    resp = server._methods["projects.get"](1, {"id": "nope"})
    assert "error" in resp


def test_delete_removes_project(tmp_path):
    pid = _call("projects.create", {"name": "Doomed", "folders": [str(tmp_path)]})["project"]["id"]
    payload = _call("projects.delete", {"id": pid})

    assert all(p["id"] != pid for p in payload["projects"])




def test_record_repos_persists_and_shows_zero_session_repo(tmp_path):
    repo = tmp_path / "fresh-repo"
    repo.mkdir()

    # Repo-first: a scanned repo with no hermes sessions still surfaces.
    _call("projects.record_repos", {"repos": [{"root": str(repo), "label": "fresh-repo"}]})

    by_label = {r["label"]: r for r in _call("projects.discover_repos")["repos"]}
    assert "fresh-repo" in by_label
    assert by_label["fresh-repo"]["sessions"] == 0


def test_scan_time_is_not_treated_as_session_activity(tmp_path):
    """A scanned repo with no sessions must not rank as recently active.

    ``discovered_repos.last_seen`` records when the disk scan last saw the
    directory. Folding it into ``last_active`` stamped every scanned checkout
    with the scan time — i.e. "just now" — so repos the user has never opened
    in Hermes outranked the ones they actually work in.
    """
    worked_in = tmp_path / "worked-in"
    worked_in.mkdir()
    subprocess.run(["git", "init"], cwd=worked_in, check=True, capture_output=True)
    server._get_db().sessions.create(NewSession(session_id="worked-in-session", source="cli", cwd=str(worked_in)))

    never_opened = tmp_path / "never-opened"
    never_opened.mkdir()

    _call(
        "projects.record_repos",
        {"repos": [{"root": str(never_opened)}, {"root": str(worked_in)}]},
    )

    by_root = {r["root"]: r for r in _call("projects.discover_repos")["repos"]}
    idle = by_root[str(never_opened)]
    active = by_root[str(worked_in)]

    assert idle["sessions"] == 0
    # A repo with no sessions has no activity to report...
    assert idle["last_active"] == 0
    # ...so the repo the user actually worked in sorts ahead of it.
    assert active["last_active"] > idle["last_active"]


def test_remote_scan_failure_merges_instead_of_replacing_cache(tmp_path, monkeypatch):
    """A backend scan that can't fully walk its roots must NOT wipe the cache.

    `projects.discover_repos` with `scan:true` asks the remote host to scan its
    own discovery roots. When one root fails to walk, the scan result is not the
    authoritative full universe — the previously cached repos must survive so a
    failed remote refresh can't blank the sidebar back to the silent, empty
    state of #81723 (regression for MEDIUM: `replace=True` was wiping on every
    call regardless of success).
    """
    from hermes_cli import projects_db as pdb
    from tui_gateway import server

    def _git_repo(path):
        repo = path
        repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        return str(repo)

    # A cached repo the partial scan never visits, parked OUTSIDE the scan roots.
    seed = _git_repo(tmp_path / "elsewhere" / "seed-repo")
    with pdb.connect_closing() as conn:
        pdb.record_discovered_repos(conn, [(seed, "seed-repo")])
        seeded = [r["root"] for r in pdb.list_discovered_repos(conn)]
    assert seed in seeded

    good = _git_repo(tmp_path / "good-repo")

    # Force one root to fail to walk: the scan becomes non-authoritative, so it
    # must merge into the cache, never wipe it.
    real_walk = os.walk
    bad_root = str(tmp_path / "unwalkable")

    def _flaky_walk(top, *a, **k):
        if top == bad_root:
            raise OSError("boom")
        yield from real_walk(top, *a, **k)

    monkeypatch.setattr(server.os, "walk", _flaky_walk)

    policy = {"enabled": True, "roots": [good, bad_root], "exclude_paths": []}

    with pdb.connect_closing() as conn:
        authoritative = server._scan_discovered_repos_remote(conn, policy)
        joined = [r["root"] for r in pdb.list_discovered_repos(conn)]

    # The scan found the good repo and merged it, but the failed root means the
    # result is not authoritative, so it must NOT have replaced the cache.
    assert not authoritative
    assert good in joined
    # The seeded repo that the partial scan never saw is still cached.
    assert seed in joined


def test_remote_scan_missing_root_does_not_wipe_cache(tmp_path):
    """A configured discovery root missing on disk must NOT wipe the cache.

    ``os.walk`` on a non-existent root silently yields nothing instead of
    raising, so a temporarily unavailable root (unmounted volume, moved path)
    would otherwise make the scan look like a genuinely empty authoritative
    set and DELETE-replace every cached repo that lived under it. The missing
    root must contribute nothing, and the scan must merge — never wipe.
    """
    from hermes_cli import projects_db as pdb
    from tui_gateway import server

    def _git_repo(path):
        repo = path
        repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        return str(repo)

    # A cached repo the scan never visits, parked OUTSIDE the scan roots.
    seed = _git_repo(tmp_path / "elsewhere" / "seed-repo")
    with pdb.connect_closing() as conn:
        pdb.record_discovered_repos(conn, [(seed, "seed-repo")])
        seeded = [r["root"] for r in pdb.list_discovered_repos(conn)]
    assert seed in seeded

    good = _git_repo(tmp_path / "good-repo")

    # This root is configured but does NOT exist on disk. os.walk on it yields
    # nothing silently — without the guard the scan would stay authoritative
    # and wipe the cache.
    missing_root = str(tmp_path / "missing-root")

    policy = {"enabled": True, "roots": [good, missing_root], "exclude_paths": []}

    with pdb.connect_closing() as conn:
        authoritative = server._scan_discovered_repos_remote(conn, policy)
        joined = [r["root"] for r in pdb.list_discovered_repos(conn)]

    # The missing root is not authoritative, so the scan must merge, not wipe.
    assert not authoritative
    assert good in joined
    # The seeded repo the missing root would have wiped is still cached.
    assert seed in joined


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory mode bits")
def test_remote_scan_unreadable_root_does_not_wipe_cache(tmp_path):
    """A configured root that exists but can't be listed must merge, never wipe.

    ``os.walk`` swallows the listing error and yields nothing, so without an error hook
    the scan looks like an authoritative empty result and DELETE-replaces the cache. An
    unreadable directory the policy excludes stays out of the verdict.
    """
    from hermes_cli import projects_db as pdb

    seed = tmp_path / "elsewhere" / "seed-repo"
    seed.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=seed, check=True)
    locked = tmp_path / "locked-root"
    scanned = tmp_path / "scanned"
    excluded = scanned / "excluded"
    for path in (locked, excluded):
        path.mkdir(parents=True)
    with pdb.connect_closing() as conn:
        pdb.record_discovered_repos(conn, [(str(seed), "seed-repo")])

    locked.chmod(0)
    excluded.chmod(0)
    try:
        with pdb.connect_closing() as conn:
            unreadable = server._scan_discovered_repos_remote(
                conn, {"enabled": True, "roots": [str(locked)], "exclude_paths": []})
            kept = [r["root"] for r in pdb.list_discovered_repos(conn)]
            excluded_only = server._scan_discovered_repos_remote(
                conn, {"enabled": True, "roots": [str(scanned)], "exclude_paths": [str(excluded)]})
    finally:
        locked.chmod(0o755)
        excluded.chmod(0o755)

    assert not unreadable
    assert str(seed) in kept
    assert excluded_only


@pytest.mark.parametrize("lands", ["before_walk", "mid_walk"])
def test_remote_scan_does_not_overwrite_a_newer_policy(tmp_path, monkeypatch, lands):
    """A scan whose policy was replaced after its request reconciled must leave the newer rows.

    Settings saves new roots while a warm-up scan of the old roots is in flight; the new policy's
    request reconciles and records first. The old scan's late write would replace those rows and
    stamp the old policy key, so the next tree read reconciles them away.
    """
    from hermes_cli import projects_db as pdb
    from tui_gateway import methods_projects

    old_repo, new_repo = tmp_path / "old" / "old-repo", tmp_path / "new" / "new-repo"
    for repo in (old_repo, new_repo):
        repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    old_policy = {"enabled": True, "roots": [str(tmp_path / "old")], "exclude_paths": []}
    new_policy = {"enabled": True, "roots": [str(tmp_path / "new")], "exclude_paths": []}
    real_walk = os.walk

    def settings_change():
        monkeypatch.setattr(server.os, "walk", real_walk)
        with pdb.connect_closing() as other:
            methods_projects.reconcile_repo_discovery_policy(other, new_policy)
            server._scan_discovered_repos_remote(other, new_policy)

    def walk_while_settings_change(top, *a, **k):
        settings_change()
        yield from real_walk(top, *a, **k)

    with pdb.connect_closing() as conn:
        methods_projects.reconcile_repo_discovery_policy(conn, old_policy)
        if lands == "before_walk":
            settings_change()
        else:
            monkeypatch.setattr(server.os, "walk", walk_while_settings_change)
        stale = server._scan_discovered_repos_remote(conn, old_policy)
        methods_projects.reconcile_repo_discovery_policy(conn, new_policy)
        roots = [r["root"] for r in pdb.list_discovered_repos(conn)]

    assert not stale
    assert roots == [str(new_repo)]


def test_remote_scan_full_authoritative_replaces_cache(tmp_path):
    """Only a fully-walked scan may replace the stale cache."""
    from hermes_cli import projects_db as pdb
    from tui_gateway import server

    def _git_repo(path):
        repo = path
        repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        return str(repo)

    # Park the stale repo OUTSIDE the scan root so the authoritative scan no
    # longer sees it, and the fresh repo inside the root it walks.
    stale = _git_repo(tmp_path / "outside" / "stale-repo")
    scandir = tmp_path / "scandir"
    scandir.mkdir()
    fresh = _git_repo(scandir / "fresh-repo")

    with pdb.connect_closing() as conn:
        pdb.record_discovered_repos(conn, [(stale, "stale-repo")])

    policy = {"enabled": True, "roots": [str(scandir)], "exclude_paths": []}

    with pdb.connect_closing() as conn:
        authoritative = server._scan_discovered_repos_remote(conn, policy)
        joined = [r["root"] for r in pdb.list_discovered_repos(conn)]

    assert authoritative
    assert fresh in joined
    # A full, authoritative scan replaced the stale cache: the old repo the
    # scan no longer saw is gone from the authoritative set.
    assert stale not in joined


def test_remote_scan_expands_tilde_and_clears_when_authoritative_scan_empty(tmp_path, monkeypatch):
    """Remote scan expands ``~`` in roots/exclusions and clears stale cache when an
    authoritative scan of configured roots finds zero repositories."""
    from hermes_cli import projects_db as pdb
    from tui_gateway import server

    fake_home = tmp_path / "home"
    scan_root = fake_home / "repos"
    kept = scan_root / "kept-repo"
    excluded = scan_root / "skip" / "ignored-repo"
    for path in (kept, excluded):
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=path, check=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))  # what expanduser reads on Windows
    policy = {"enabled": True, "roots": ["~/repos/"], "exclude_paths": ["~/repos/skip"]}

    with pdb.connect_closing() as conn:
        authoritative = server._scan_discovered_repos_remote(conn, policy)
        rows = pdb.list_discovered_repos(conn)

    assert authoritative
    assert [(r["root"], r["label"]) for r in rows] == [(str(kept), "kept-repo")]

    # The repo is deleted from disk; the next scan of the same roots finds nothing.
    shutil.rmtree(kept)
    with pdb.connect_closing() as conn:
        authoritative_empty = server._scan_discovered_repos_remote(conn, policy)
        remaining = pdb.list_discovered_repos(conn)

    assert authoritative_empty
    assert remaining == []


def test_terminal_session_persists_its_launch_cwd():
    """A terminal session's cwd IS its workspace, so the row must record it.

    The user cd'd into that directory before running hermes. Dropping it left
    the row with no cwd and no git_repo_root, so the sidebar could never place
    the session under its project.
    """
    for source in ("tui", "cli"):
        assert server._persisted_session_cwd(
            {"source": source, "cwd": "/somewhere/a-repo"}
        ) == "/somewhere/a-repo"


def test_desktop_launch_cwd_is_not_persisted_as_a_workspace():
    # The desktop launches from wherever the bundle was opened, so an unpicked
    # cwd is an artifact — those chats belong under "No workspace".
    assert server._persisted_session_cwd({"source": "desktop", "cwd": "/opt/whatever"}) is None

    # An explicit pick is always honored, desktop included.
    assert server._persisted_session_cwd(
        {"source": "desktop", "cwd": "/picked/repo", "explicit_cwd": True}
    ) == "/picked/repo"


def test_explicit_desktop_and_terminal_cwds_are_context_workspaces():
    assert server._context_cwd_is_launch_artifact(
        {"source": "desktop", "cwd": "/picked/repo", "explicit_cwd": True}
    ) is False
    assert server._context_cwd_is_launch_artifact(
        {"source": "tui", "cwd": "/opt/hermes"}
    ) is False


@pytest.mark.parametrize(
    ("explicit_cwd", "launch_artifact"),
    [(True, False), (False, True)],
)
def test_desktop_agent_rebuild_preserves_workspace_provenance(
    monkeypatch, explicit_cwd, launch_artifact
):
    captured = {}
    session = {
        "agent": object(),
        "attached_images": [],
        "cwd": "/picked/repo" if explicit_cwd else "/opt/hermes",
        "edit_snapshots": {},
        "explicit_cwd": explicit_cwd,
        "history": ["old"],
        "history_lock": threading.Lock(),
        "history_version": 0,
        "image_counter": 0,
        "running": False,
        "session_key": "stored-session",
        "show_reasoning": False,
        "source": "desktop",
        "tool_progress_mode": "off",
        "tool_started_at": {},
    }

    def _make_agent(*_args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(server, "_set_session_context", lambda _key: [])
    monkeypatch.setattr(server, "_clear_session_context", lambda _tokens: None)
    monkeypatch.setattr(server, "_make_agent", _make_agent)
    monkeypatch.setattr(server, "_config_model_target", lambda: None)
    monkeypatch.setattr(server, "_load_show_reasoning", lambda: False)
    monkeypatch.setattr(server, "_load_tool_progress_mode", lambda: "off")
    monkeypatch.setattr(server, "_session_info", lambda *_args: {})
    monkeypatch.setattr(server, "_emit", lambda *_args: None)
    monkeypatch.setattr(server, "_restart_slash_worker", lambda *_args: None)

    server._reset_session_agent("live-session", session)

    assert captured["context_cwd_is_launch_artifact"] is launch_artifact


def test_home_container_dirs_are_never_a_workspace(tmp_path):
    """`/home` and `/Users` hold homes; they are not workspaces themselves.

    A session whose cwd is one of them used to be promoted to its own auto
    project, so the sidebar showed a second row labelled "home" sitting right
    next to the synthetic Home bucket. Both POSIX spellings are excluded on
    every host: either can reach a local row (macOS ships an empty `/home`
    stub) or arrive from a container/remote shell.
    """
    home = os.path.realpath(os.path.expanduser("~"))

    for path in (os.sep, home, os.path.dirname(home), "/home", "/Users"):
        assert server._is_session_cwd_junk(path), path
        assert server._is_repo_junk(path), path

    # An ordinary directory is still a workspace.
    workspace = tmp_path / "a-repo"
    workspace.mkdir()
    assert not server._is_session_cwd_junk(str(workspace))
    assert not server._is_repo_junk(str(workspace))


def test_disabled_discovery_clears_cache_and_rejects_new_scan(monkeypatch, tmp_path):
    repo = tmp_path / "cached-repo"
    repo.mkdir()
    session_repo = tmp_path / "session-repo"
    session_repo.mkdir()
    subprocess.run(
        ["git", "init"], cwd=session_repo, check=True, capture_output=True
    )
    server._get_db().sessions.create(NewSession(session_id="session-repo", source="cli", cwd=str(session_repo)))
    _call("projects.record_repos", {"repos": [{"root": str(repo)}]})

    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {
            "desktop": {
                "repo_scan_enabled": False,
                "repo_scan_roots": [],
                "repo_scan_exclude_paths": [],
            }
        },
    )
    result = _call(
        "projects.record_repos",
        {
            "repos": [{"root": str(repo)}],
            "discovery_policy": {
                "enabled": False,
                "roots": [],
                "exclude_paths": [],
            },
        },
    )

    assert result["accepted"] is False
    assert all(item["root"] != str(repo) for item in result["repos"])
    assert any(item["root"] == str(session_repo) for item in result["repos"])


def test_nondefault_policy_rejects_stale_or_legacy_results(monkeypatch, tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    policy = {
        "enabled": True,
        "roots": [str(root)],
        "exclude_paths": [],
    }
    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {
            "desktop": {
                "repo_scan_enabled": True,
                "repo_scan_roots": [str(root)],
                "repo_scan_exclude_paths": [],
            }
        },
    )

    legacy = _call("projects.record_repos", {"repos": [{"root": str(root)}]})
    stale = _call(
        "projects.record_repos",
        {
            "repos": [{"root": str(root)}],
            "discovery_policy": {**policy, "roots": [str(tmp_path / "other")]},
        },
    )
    accepted = _call(
        "projects.record_repos",
        {"repos": [{"root": str(root)}], "discovery_policy": policy},
    )

    assert legacy["accepted"] is False
    assert stale["accepted"] is False
    assert accepted["accepted"] is True
    assert any(item["root"] == str(root) for item in accepted["repos"])


def _profile_dir(tmp_path: Path, name: str) -> Path:
    home = tmp_path / "homes" / name
    home.mkdir(parents=True, exist_ok=True)
    return home


def _bind_profiles(monkeypatch, tmp_path: Path, homes: dict[str, Path]) -> None:
    """Resolve profile names to this test's throwaway homes.

    Unmapped names resolve to a path that does not exist, which is how the
    gateway detects "not a real profile on this host" and stays on launch.
    """
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir",
        lambda name: homes.get(name, tmp_path / "homes" / "missing" / name),
    )


def _create_project(home: Path, name: str, folder: Path, *, use: bool = False) -> dict:
    """Create a project in ``home``'s projects.db via the real RPC."""
    token = set_hermes_home_override(home)
    try:
        return _call(
            "projects.create", {"name": name, "folders": [str(folder)], "use": use}
        )["project"]
    finally:
        reset_hermes_home_override(token)


def _create_session(home: Path, session_id: str, cwd: Path) -> None:
    """Seed one message-bearing session in ``home``'s state.db."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli", cwd=str(cwd))
        seed_messages(db, session_id, {"role": "user", "content": f"hello from {session_id}"})


@contextlib.contextmanager
def _serving_launch_profile(launch_home: Path):
    """Run the handlers as a backend launched under ``launch_home``.

    Both the ambient override AND ``server._hermes_home`` point at it: once the process
    multiplexes, a launch-profile RPC binds the server's own launch home (#118538), so an
    override alone no longer stands in for "this backend was launched here"."""
    from persistence_assembly import open_persistence, profile_scope

    token = set_hermes_home_override(launch_home)
    prev_db, prev_error, prev_home = server._db, server._db_error, server._hermes_home
    server._hermes_home = launch_home
    server._db = open_persistence(profile_scope(home=launch_home), eager=True)
    server._db_error = None
    try:
        yield
    finally:
        server._db.close()
        server._db, server._db_error, server._hermes_home = prev_db, prev_error, prev_home
        reset_hermes_home_override(token)


def _cached_repo_labels(home: Path) -> list[str]:
    """Labels in ``home``'s discovered-repo cache, read straight off disk."""
    from hermes_cli import projects_db as pdb

    with pdb.connect_closing(home / "projects.db") as conn:
        return sorted(str(entry.get("label") or "") for entry in pdb.list_discovered_repos(conn))


def test_projects_reads_are_scoped_to_the_requested_profile(monkeypatch, tmp_path):
    """A ``profile`` param reads that profile's projects.db AND its state.db."""
    launch_home = _profile_dir(tmp_path, "launch")
    coder_home = _profile_dir(tmp_path, "coder")
    launch_repo = tmp_path / "repos" / "launch-repo"
    coder_repo = tmp_path / "repos" / "coder-repo"
    launch_repo.mkdir(parents=True)
    coder_repo.mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home, "coder": coder_home})

    launch_project = _create_project(launch_home, "Launch", launch_repo, use=True)
    coder_project = _create_project(coder_home, "Coder", coder_repo, use=True)
    _create_session(launch_home, "launch-session", launch_repo)
    _create_session(coder_home, "coder-session", coder_repo)

    with _serving_launch_profile(launch_home):
        launch_listing = _call("projects.list")
        coder_listing = _call("projects.list", {"profile": "coder"})
        launch_tree = _call("projects.tree")
        coder_tree = _call("projects.tree", {"profile": "coder"})
        coder_sessions = _call(
            "projects.project_sessions",
            {"profile": "coder", "project_id": coder_project["id"]},
        )
        # The override must not leak: the very next unscoped read is launch again.
        launch_again = _call("projects.list")

    assert [p["name"] for p in launch_listing["projects"]] == ["Launch"]
    assert [p["name"] for p in coder_listing["projects"]] == ["Coder"]
    assert launch_listing["active_id"] == launch_project["id"]
    assert coder_listing["active_id"] == coder_project["id"]
    assert launch_again == launch_listing

    assert [p["label"] for p in launch_tree["projects"]] == ["Launch"]
    assert [p["label"] for p in coder_tree["projects"]] == ["Coder"]
    # Session counts prove the SESSION db was swapped too, not just projects.db.
    assert launch_tree["projects"][0]["sessionCount"] == 1
    assert coder_tree["projects"][0]["sessionCount"] == 1
    assert launch_tree["scoped_session_ids"] == ["launch-session"]
    assert coder_tree["scoped_session_ids"] == ["coder-session"]
    assert [s["profile"] for s in coder_tree["projects"][0]["previewSessions"]] == ["coder"]

    assert coder_sessions["project"]["id"] == coder_project["id"]
    assert coder_sessions["project"]["sessionCount"] == 1
    lane = coder_sessions["project"]["repos"][0]["groups"][0]
    assert [s["id"] for s in lane["sessions"]] == ["coder-session"]
    assert [s["profile"] for s in lane["sessions"]] == ["coder"]


def test_projects_tree_is_scoped_to_the_requested_profile(monkeypatch, tmp_path):
    """``projects.tree`` on its own reads the requested profile's stores."""
    launch_home = _profile_dir(tmp_path, "launch")
    coder_home = _profile_dir(tmp_path, "coder")
    launch_repo = tmp_path / "repos" / "tree-launch"
    coder_repo = tmp_path / "repos" / "tree-coder"
    launch_repo.mkdir(parents=True)
    coder_repo.mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home, "coder": coder_home})

    _create_project(launch_home, "Launch", launch_repo, use=True)
    _create_project(coder_home, "Coder", coder_repo, use=True)
    _create_session(launch_home, "tree-launch-session", launch_repo)
    _create_session(coder_home, "tree-coder-session", coder_repo)

    with _serving_launch_profile(launch_home):
        coder_tree = _call("projects.tree", {"profile": "coder"})
        launch_tree = _call("projects.tree")

    assert [p["label"] for p in coder_tree["projects"]] == ["Coder"]
    assert coder_tree["scoped_session_ids"] == ["tree-coder-session"]
    assert [p["label"] for p in launch_tree["projects"]] == ["Launch"]
    assert launch_tree["scoped_session_ids"] == ["tree-launch-session"]


def test_project_sessions_is_scoped_to_the_requested_profile(monkeypatch, tmp_path):
    """``projects.project_sessions`` on its own hydrates from the requested profile."""
    launch_home = _profile_dir(tmp_path, "launch")
    coder_home = _profile_dir(tmp_path, "coder")
    launch_repo = tmp_path / "repos" / "drill-launch"
    coder_repo = tmp_path / "repos" / "drill-coder"
    launch_repo.mkdir(parents=True)
    coder_repo.mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home, "coder": coder_home})

    launch_project = _create_project(launch_home, "Launch", launch_repo, use=True)
    coder_project = _create_project(coder_home, "Coder", coder_repo, use=True)
    _create_session(launch_home, "drill-launch-session", launch_repo)
    _create_session(coder_home, "drill-coder-session", coder_repo)

    with _serving_launch_profile(launch_home):
        coder_drill = _call(
            "projects.project_sessions",
            {"profile": "coder", "project_id": coder_project["id"]},
        )
        launch_drill = _call(
            "projects.project_sessions", {"project_id": launch_project["id"]}
        )

    assert coder_drill["project"] is not None
    assert coder_drill["project"]["id"] == coder_project["id"]
    coder_lane = coder_drill["project"]["repos"][0]["groups"][0]
    assert [s["id"] for s in coder_lane["sessions"]] == ["drill-coder-session"]

    assert launch_drill["project"]["id"] == launch_project["id"]
    launch_lane = launch_drill["project"]["repos"][0]["groups"][0]
    assert [s["id"] for s in launch_lane["sessions"]] == ["drill-launch-session"]


def test_record_repos_writes_to_the_requested_profiles_projects_db(monkeypatch, tmp_path):
    """The scan cache is per-profile: a scoped write must not land on launch."""
    launch_home = _profile_dir(tmp_path, "launch")
    coder_home = _profile_dir(tmp_path, "coder")
    launch_repo = tmp_path / "repos" / "launch-scan"
    coder_repo = tmp_path / "repos" / "coder-scan"
    launch_repo.mkdir(parents=True)
    coder_repo.mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home, "coder": coder_home})

    with _serving_launch_profile(launch_home):
        _call("projects.record_repos", {"repos": [{"root": str(launch_repo), "label": "launch"}]})
        _call(
            "projects.record_repos",
            {"profile": "coder", "repos": [{"root": str(coder_repo), "label": "coder"}]},
        )

        launch_repos = _call("projects.discover_repos")["repos"]
        coder_repos = _call("projects.discover_repos", {"profile": "coder"})["repos"]

    assert [repo["label"] for repo in launch_repos] == ["launch"]
    assert [repo["label"] for repo in coder_repos] == ["coder"]
    assert _cached_repo_labels(launch_home) == ["launch"]
    assert _cached_repo_labels(coder_home) == ["coder"]


def test_projects_without_a_profile_stay_on_the_launch_home(monkeypatch, tmp_path):
    """Only omitted/blank profiles use launch data; unknown targets fail closed."""
    launch_home = _profile_dir(tmp_path, "launch")
    coder_home = _profile_dir(tmp_path, "coder")
    repo = tmp_path / "repos" / "launch-only"
    repo.mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home, "coder": coder_home})

    with _serving_launch_profile(launch_home):
        created = _call(
            "projects.create", {"name": "Launch only", "folders": [str(repo)], "use": True}
        )["project"]
        _call("projects.record_repos", {"repos": [{"root": str(repo), "label": "only"}]})

        omitted = _call("projects.list")
        blank = _call("projects.list", {"profile": ""})
        with pytest.raises(FileNotFoundError, match="not-a-profile"):
            _call("projects.list", {"profile": "not-a-profile"})
        with pytest.raises(FileNotFoundError, match="not-a-profile"):
            _call("projects.create", {"profile": "not-a-profile", "name": "Wrong target"})
        assert _call("projects.list") == omitted

    assert [p["name"] for p in omitted["projects"]] == ["Launch only"]
    assert blank == omitted
    assert omitted["active_id"] == created["id"]

    assert _cached_repo_labels(launch_home) == ["only"]
    assert not (coder_home / "projects.db").exists()
    assert not (Path(os.environ["HERMES_HOME"]) / "projects.db").exists()


def test_projects_tree_leaves_messaging_sessions_to_their_own_section(monkeypatch, tmp_path):
    """Telegram/Slack rows have their own Messaging section; with no workspace cwd they
    used to land in Home as well, listing the same conversation twice."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    launch_home = _profile_dir(tmp_path, "launch")
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home})
    with open_persistence(profile_scope(home=launch_home)) as db:
        for session_id, source in (("local-chat", "desktop"), ("tg-chat", "telegram"), ("slack-chat", "slack")):
            seed_session(db, session_id, source)
            seed_messages(db, session_id, {"role": "user", "content": f"hello from {session_id}"})

    with _serving_launch_profile(launch_home):
        tree = _call("projects.tree")

    assert tree["scoped_session_ids"] == ["local-chat"]
    home = next(p for p in tree["projects"] if p.get("isNoProject"))
    assert [s["id"] for s in home["previewSessions"]] == ["local-chat"]


def test_projects_tree_session_rows_carry_read_state(monkeypatch, tmp_path):
    """``projects.tree`` and ``projects.project_sessions`` rows expose the shared read state (#171466)."""
    from persistence_assembly import open_persistence, profile_scope

    launch_home = _profile_dir(tmp_path, "launch")
    repo = tmp_path / "repo"
    repo.mkdir()
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home})
    project = _create_project(launch_home, "Launch", repo, use=True)
    for session_id in ("untracked-session", "read-session", "unread-session"):
        _create_session(launch_home, session_id, repo)
    with open_persistence(profile_scope(home=launch_home)) as db:
        assert db.sessions.set_read("read-session", read=True) is True
        assert db.sessions.set_read("unread-session", read=False) is True

    with _serving_launch_profile(launch_home):
        tree = _call("projects.tree")
        drill = _call("projects.project_sessions", {"project_id": project["id"]})

    workspace = next(p for p in tree["projects"] if p["label"] == "Launch")
    previews = {s["id"]: s for s in workspace["previewSessions"]}
    lane = drill["project"]["repos"][0]["groups"][0]
    lane_rows = {s["id"]: s for s in lane["sessions"]}
    for rows in (previews, lane_rows):
        assert set(rows) == {"untracked-session", "read-session", "unread-session"}
        assert rows["untracked-session"]["unread"] is False
        assert rows["untracked-session"]["last_read_at"] is None
        assert rows["read-session"]["unread"] is False
        assert rows["read-session"]["last_read_at"] > 0
        assert rows["unread-session"]["unread"] is True
        assert rows["unread-session"]["last_read_at"] == 0.0


@pytest.mark.parametrize("params", [{}, {"per_project_limit": 25}], ids=["overview", "paged"])
def test_projects_tree_marks_the_folder_of_an_archived_project(monkeypatch, tmp_path, params):
    """Archiving leaves the project's chats in an auto group for its folder. The group says so, so a
    project picker can leave it out; a sibling folder no project declares is never marked."""
    launch_home = _profile_dir(tmp_path, "launch")
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home})
    folders = {name: tmp_path / name for name in ("retired", "loose")}
    for name, folder in folders.items():
        folder.mkdir()
        _create_session(launch_home, f"{name}-chat", folder)
    pid = _create_project(launch_home, "Retired", folders["retired"])["id"]

    def groups():
        return {p["path"]: (p["isAuto"], bool(p.get("inArchivedProject"))) for p in _call("projects.tree", params)["projects"]}

    loose = {str(folders["loose"]): (True, False)}
    with _serving_launch_profile(launch_home):
        _call("projects.archive", {"id": pid})
        assert groups() == {str(folders["retired"]): (True, True), **loose}
        _call("projects.archive", {"id": pid, "restore": True})
        assert groups() == {str(folders["retired"]): (False, False), **loose}


def test_projects_tree_marks_an_archived_folder_declared_through_a_symlink(monkeypatch, tmp_path):
    """Git names the resolved root, so the declared symlink has to be compared by its real path. Archiving a
    linked worktree or a subfolder never marks the repository they share with other chats."""
    launch_home = _profile_dir(tmp_path, "launch")
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home})
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C"]
    declared = {}
    for name in ("linked", "worktree", "subfolder"):
        repo = tmp_path / name
        (repo / "src").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run([*git, str(repo), "commit", "-q", "--allow-empty", "-m", "start"], check=True)
        _create_session(launch_home, f"{name}-chat", repo)
        declared[name] = repo / "src" if name == "subfolder" else tmp_path / f"{name}-declared"
    declared["linked"].symlink_to(tmp_path / "linked", target_is_directory=True)
    subprocess.run([*git, str(tmp_path / "worktree"), "worktree", "add", "-q", str(declared["worktree"])], check=True)

    with _serving_launch_profile(launch_home):
        for name, folder in declared.items():
            _call("projects.archive", {"id": _create_project(launch_home, name, folder)["id"]})
        marked = {p["label"]: bool(p.get("inArchivedProject")) for p in _call("projects.tree")["projects"]}

    assert marked == {"linked": True, "worktree": False, "subfolder": False}


def test_projects_tree_names_the_folders_its_chats_reach_through_a_symlink(monkeypatch, tmp_path):
    """Only this machine can tell a client that a chat's folder, as written, is an archived project's."""
    from tui_gateway import git_probe

    probe = git_probe.run_git
    monkeypatch.setattr(git_probe, "run_git", lambda cwd, *args: probe(os.path.realpath(cwd), *args))  # as git does
    launch_home = _profile_dir(tmp_path, "launch")
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home})
    for name in ("mine", "other"):
        (tmp_path / "real" / name / "src").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(tmp_path / "real" / name)], check=True)
        _create_session(launch_home, f"{name}-plain", tmp_path / "real" / name / "src")
    (tmp_path / "above").symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "link").symlink_to(tmp_path / "real" / "mine", target_is_directory=True)
    (tmp_path / "other-link").symlink_to(tmp_path / "real" / "other", target_is_directory=True)
    written = [tmp_path / "link", tmp_path / "link" / "src", tmp_path / "above" / "mine"]
    for index, cwd in enumerate(written):
        _create_session(launch_home, f"linked-{index}", cwd)

    with _serving_launch_profile(launch_home):
        projects = [_create_project(launch_home, "Mine", tmp_path / "real" / "mine"),
                    _create_project(launch_home, "Other", tmp_path / "other-link")]
        assert not any("linkedCwds" in p for p in _call("projects.tree")["projects"])
        for project in projects:
            _call("projects.archive", {"id": project["id"]})
        nodes = {p["label"]: p for p in _call("projects.tree")["projects"]}

    assert nodes["mine"]["inArchivedProject"] and nodes["other"]["inArchivedProject"]
    assert nodes["mine"]["linkedCwds"] == sorted(map(str, written))
    assert nodes["other"]["linkedCwds"] == [str(tmp_path / "other-link")]


def test_project_tree_rows_name_every_lineage_segment():
    """A row names its segments in ``_lineage_ids`` whether or not it has a compression root: a compression tip
    carries its chain, a local conversation reset once carries both segments with no root, a plain row None."""
    import json

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    db = open_persistence(profile_scope())
    try:
        for offset, (sid, source, parent, end) in enumerate((
                ("plain", "cli", None, None), ("comp-root", "cli", None, "compression"),
                ("comp-tip", "cli", "comp-root", None), ("loc-a", "local", None, "session_reset"),
                ("loc-b", "local", "loc-a", None))):
            seed_session(db, sid, source, parent_session_id=parent)
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET started_at=? WHERE id=?", (1_700_000_000.0 + offset, sid)))
            seed_messages(db, sid, {"role": "user", "content": f"hello from {sid}"})
            if end:
                db.sessions.end(sid, end)
        db.sessions.patch_model_config("loc-b", {"_reset_from": "loc-a"})
        db.state_meta.set(
            "gateway.local_policy.v1:loc-a", json.dumps({"session_id": "loc-a", "lineage": ["loc-a", "loc-b"]}))
        with server._persistence_for(db) as persistence:
            sessions = server._project_tree_inputs(persistence, 2000, include_discovered=False)[0]
    finally:
        db.close()

    rows = {row["id"]: (row["_lineage_root_id"], row["_lineage_ids"]) for row in sessions}
    assert rows == {
        "plain": (None, None),
        "comp-tip": ("comp-root", ["comp-root", "comp-tip"]),
        "loc-b": (None, ["loc-a", "loc-b"]),
    }


_TREE_SHAPES = pytest.mark.parametrize(
    ("method", "params"),
    [
        ("projects.tree", {}),
        ("projects.tree", {"per_project_limit": 25}),
        ("projects.project_sessions", {}),
        ("projects.project_sessions", {"limit": 25}),
    ],
    ids=["tree-overview", "tree-paged", "drill-in", "drill-in-paged"],
)


def _seed_tree_session(monkeypatch, tmp_path, method, params):
    launch_home = _profile_dir(tmp_path, "launch")
    repo = tmp_path / "repo"
    repo.mkdir()
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home})
    project = _create_project(launch_home, "Launch", repo, use=True)
    _create_session(launch_home, "tree-session", repo)
    call_params = dict(params)
    if method == "projects.project_sessions":
        call_params["project_id"] = project["id"]
    return launch_home, call_params


def _assert_tree_session(method, result):
    if method == "projects.tree":
        assert result["scoped_session_ids"] == ["tree-session"]
    else:
        lane = result["project"]["repos"][0]["groups"][0]
        assert [s["id"] for s in lane["sessions"]] == ["tree-session"]


def _exhaust_shared_read_pool(monkeypatch):
    holder = raw_holder(server._db)
    monkeypatch.setattr(holder, "_checkout_read_conn", lambda: None)
    return holder


@pytest.mark.requires_wal
@_TREE_SHAPES
def test_projects_tree_reads_while_gateway_writer_mutex_is_held(monkeypatch, tmp_path, method, params):
    launch_home, call_params = _seed_tree_session(monkeypatch, tmp_path, method, params)

    with _serving_launch_profile(launch_home):
        result = while_writer_mutex_held(server._db, monkeypatch, lambda: _call(method, call_params))
        _assert_tree_session(method, result)


@pytest.mark.requires_wal
@_TREE_SHAPES
@pytest.mark.parametrize("failing", ["connect", "enter"])
def test_projects_tree_reads_the_shared_store_when_no_reader_can_open(monkeypatch, tmp_path, method, params, failing):
    import sqlite3

    import persistence_assembly
    import storage_user_copy

    launch_home, call_params = _seed_tree_session(monkeypatch, tmp_path, method, params)

    with _serving_launch_profile(launch_home):
        _exhaust_shared_read_pool(monkeypatch)
        monkeypatch.setattr(storage_user_copy, "_last_init_error", None)

        def fail_reader_open(self, timeout):
            raise sqlite3.OperationalError("unable to open database file")

        @contextlib.contextmanager
        def fail_reader_enter(path, **kwargs):
            raise OSError("cannot resolve the store path")
            yield

        if failing == "connect":
            monkeypatch.setattr(holder_type(), "_connect_read_only", fail_reader_open)
        else:
            monkeypatch.setattr(persistence_assembly, "open_persistence_reader", fail_reader_enter)
        _assert_tree_session(method, _call(method, call_params))
        assert storage_user_copy.get_last_init_error() is None


def test_projects_tree_excludes_added_messaging_sources(tmp_path):
    """projects.tree excludes every added messaging source while keeping local desktop sessions."""
    from tests.fixtures.storage_seed import seed_messages, seed_session

    repo = tmp_path / "workspace"
    repo.mkdir()
    _call("projects.create", {"name": "Workspace", "folders": [str(repo)], "use": True})

    db = server._get_db()
    seed_session(db, "local-desktop", "desktop", cwd=str(repo))
    seed_messages(db, "local-desktop", {"role": "user", "content": "hello desktop"})
    messaging_sources = (
        "teams",
        "whatsapp_cloud",
        "irc",
        "line",
        "simplex",
        "buzz",
        "ntfy",
        "raft",
        "googlechat",
        "google_chat",
    )
    for src in messaging_sources:
        sid = f"msg-{src}"
        seed_session(db, sid, src, cwd=str(repo))
        seed_messages(db, sid, {"role": "user", "content": f"hello {src}"})

    tree = _call("projects.tree")
    workspace = next(p for p in tree["projects"] if p["label"] == "Workspace")
    assert tree["scoped_session_ids"] == ["local-desktop"]
    assert [s["id"] for s in workspace["previewSessions"]] == ["local-desktop"]
