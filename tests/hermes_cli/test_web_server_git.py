import asyncio
import os
import subprocess
import threading
from pathlib import Path

import pytest

from hermes_cli import web_server
from hermes_cli.web_routers import git as git_router

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient


@pytest.fixture(autouse=True)
def reset_gh_auth_probe_state():
    previous = (git_router._gh_auth_cache, git_router._gh_auth_probe_task, git_router._gh_auth_probe_started)
    git_router._gh_auth_cache, git_router._gh_auth_probe_task, git_router._gh_auth_probe_started = None, None, 0.0
    try:
        yield
    finally:
        git_router._gh_auth_cache, git_router._gh_auth_probe_task, git_router._gh_auth_probe_started = previous


class _GhProbe:
    """Stand-in for ``_probe_gh_auth``: blocks until released, reports how many ran and how many overlapped."""

    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()
        self.calls, self.running, self.peak, self.logged_in = 0, 0, 0, False
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            self.calls += 1
            self.running += 1
            self.peak = max(self.peak, self.running)
        answer = self.logged_in  # read at START, like the real `gh auth status`
        self.started.set()
        assert self.release.wait(timeout=2)
        with self._lock:
            self.running -= 1
        return {"available": True, "authenticated": answer}


def test_gh_auth_concurrent_cache_misses_share_one_probe(monkeypatch):
    """Overlapping requests never start a second `gh` while one is in flight (#111509)."""
    probe = _GhProbe()
    monkeypatch.setattr(git_router, "_probe_gh_auth", probe)

    async def exercise():
        tasks = [asyncio.create_task(git_router.gh_auth_status_route()) for _ in range(5)]
        while not probe.started.is_set():
            await asyncio.sleep(0)
        probe.release.set()
        return await asyncio.gather(*tasks)

    assert asyncio.run(exercise()) == [{"available": True, "authenticated": False}] * 5
    assert (probe.calls, probe.peak) == (1, 1)


def test_gh_auth_refresh_waits_out_a_probe_started_before_it(monkeypatch):
    """``refresh=true`` issued after `gh auth login` must not adopt the answer of a probe that started
    while still logged out — and must not run a second `gh` concurrently to get its own."""
    probe = _GhProbe()
    monkeypatch.setattr(git_router, "_probe_gh_auth", probe)

    async def exercise():
        stale = asyncio.create_task(git_router.gh_auth_status_route())  # cache miss while logged out
        while not probe.started.is_set():
            await asyncio.sleep(0)
        probe.logged_in = True  # `gh auth login` completes
        refreshed = asyncio.create_task(git_router.gh_auth_status_route(refresh=True))
        await asyncio.sleep(0)
        probe.release.set()
        return await stale, await refreshed, await git_router.gh_auth_status_route()

    stale, refreshed, cached = asyncio.run(exercise())
    assert stale == {"available": True, "authenticated": False}
    assert refreshed == {"available": True, "authenticated": True}
    assert cached == {"available": True, "authenticated": True}  # the TTL cache holds the fresh answer
    assert (probe.calls, probe.peak) == (2, 1)


@pytest.fixture
def client():
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous is None:
            try:
                delattr(web_server.app.state, "auth_required")
            except AttributeError:
                pass
        else:
            web_server.app.state.auth_required = previous


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    # A tracked modification + a brand-new untracked file (the new-file case the
    # rail/review must surface).
    (root / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (root / "new.py").write_text("print(1)\nprint(2)\n", encoding="utf-8")
    return root










def test_stage_commit_roundtrip_clears_changes(client, repo):
    assert client.post("/api/git/review/stage", json={"path": str(repo), "file": "a.txt"}).json() == {"ok": True}
    staged = client.get("/api/git/status", params={"path": str(repo)}).json()
    assert staged["staged"] >= 1

    assert client.post(
        "/api/git/review/commit", json={"path": str(repo), "message": "tracked change", "push": False}
    ).json() == {"ok": True}

    after = client.get("/api/git/status", params={"path": str(repo)}).json()
    # The tracked change is committed; only the untracked file remains.
    assert after["changed"] == 1
    assert after["untracked"] == 1






def test_review_lists_new_files_a_repo_config_hides_because_revert_all_deletes_them(client, repo):
    subprocess.run(["git", "config", "status.showUntrackedFiles", "no"], cwd=repo, check=True)
    (Path(repo) / "new-work.txt").write_text("work\n", encoding="utf-8")

    listed = client.get("/api/git/review/list", params={"path": str(repo), "scope": "uncommitted"}).json()["files"]
    client.post("/api/git/review/revert", json={"path": str(repo), "file": None}).raise_for_status()

    assert not (Path(repo) / "new-work.txt").exists()
    assert "new-work.txt" in [f["path"] for f in listed]


def test_review_keeps_one_row_per_new_file_when_the_repo_asks_for_all(client, repo):
    subprocess.run(["git", "config", "status.showUntrackedFiles", "all"], cwd=repo, check=True)
    keep, drop = Path(repo) / "notes" / "sub" / "draft", Path(repo) / "notes" / "notes"
    keep.parent.mkdir(parents=True)
    keep.write_text("keep\n", encoding="utf-8")
    drop.write_text("drop\n", encoding="utf-8")

    listed = client.get("/api/git/review/list", params={"path": str(repo), "scope": "uncommitted"}).json()["files"]
    client.post("/api/git/review/revert", json={"path": str(repo), "file": "notes/notes"}).raise_for_status()

    assert {"notes/notes", "notes/sub/draft"} <= {f["path"] for f in listed}
    assert keep.exists() and not drop.exists()


def _staged_names(repo: Path) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    return out.split()


def test_revert_discards_a_new_file_that_is_already_staged(client, repo):
    new = Path(repo) / "staged-new.txt"
    new.write_text("fresh\n", encoding="utf-8")
    client.post("/api/git/review/stage", json={"path": str(repo), "file": "staged-new.txt"}).raise_for_status()
    assert _staged_names(repo) == ["staged-new.txt"]

    client.post("/api/git/review/revert", json={"path": str(repo), "file": "staged-new.txt"}).raise_for_status()

    assert not new.exists()
    assert _staged_names(repo) == []
    # The other rows are untouched.
    assert (Path(repo) / "a.txt").read_text(encoding="utf-8") == "one\ntwo\nthree\n"
    assert (Path(repo) / "new.py").exists()


def test_revert_all_discards_a_new_file_that_is_already_staged(client, repo):
    new = repo / "new2.py"
    new.write_text("print(3)\n", encoding="utf-8")
    client.post("/api/git/review/stage", json={"path": str(repo), "file": None}).raise_for_status()
    assert set(_staged_names(repo)) == {"a.txt", "new.py", "new2.py"}

    client.post("/api/git/review/revert", json={"path": str(repo), "file": None}).raise_for_status()

    assert _staged_names(repo) == []
    assert (repo / "a.txt").read_text(encoding="utf-8") == "one\ntwo\n"
    assert not (repo / "new.py").exists() and not new.exists()


def test_revert_works_in_a_repository_that_has_no_commits_yet(client, tmp_path):
    root = tmp_path / "unborn"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "new.txt").write_text("fresh\n", encoding="utf-8")
    client.post("/api/git/review/stage", json={"path": str(root), "file": "new.txt"}).raise_for_status()

    client.post("/api/git/review/revert", json={"path": str(root), "file": None}).raise_for_status()

    assert _staged_names(root) == []
    assert not (root / "new.txt").exists()


def test_revert_removes_force_added_ignored_files_without_touching_other_ignored_files(client, repo):
    (repo / ".gitignore").write_text("*.ignored\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-qm", "add gitignore")

    (repo / "keep.ignored").write_text("keep\n", encoding="utf-8")
    (repo / "single.ignored").write_text("drop-one\n", encoding="utf-8")
    _git(repo, "add", "-f", "single.ignored")

    client.post("/api/git/review/revert", json={"path": str(repo), "file": "single.ignored"}).raise_for_status()
    assert not (repo / "single.ignored").exists()
    assert (repo / "keep.ignored").exists()

    (repo / "bulk.ignored").write_text("drop-all\n", encoding="utf-8")
    _git(repo, "add", "-f", "bulk.ignored")

    client.post("/api/git/review/revert", json={"path": str(repo), "file": None}).raise_for_status()
    assert not (repo / "bulk.ignored").exists()
    assert (repo / "keep.ignored").exists()


def test_revert_surfaces_ls_files_lookup_failure_instead_of_skipping_checkout(client, repo, monkeypatch):
    from hermes_cli import web_git

    real_git_ok = web_git._git_ok
    calls = 0

    def fail_second_ls_files(cwd, args):
        nonlocal calls
        if args and args[0] == "ls-files":
            calls += 1
            if calls == 2:
                raise RuntimeError("ls-files lookup timed out")
        return real_git_ok(cwd, args)

    monkeypatch.setattr(web_git, "_git_ok", fail_second_ls_files)

    refused = client.post("/api/git/review/revert", json={"path": str(repo), "file": "a.txt"})
    assert refused.status_code == 400
    assert "ls-files lookup timed out" in refused.json()["detail"]
    assert (Path(repo) / "a.txt").read_text(encoding="utf-8") == "one\ntwo\nthree\n"


def test_revert_from_subdirectory_uses_the_listed_root_path(client, repo):
    sub = repo / "sub"
    sub.mkdir()
    (sub / "new.py").write_text("keep", encoding="utf-8")
    _git(repo, "add", "new.py", "sub/new.py")
    rows = client.get("/api/git/review/list", params={"path": str(sub), "scope": "uncommitted"}).json()["files"]
    assert {row["path"] for row in rows} >= {"new.py", "sub/new.py"}

    client.post("/api/git/review/revert", json={"path": str(sub), "file": "new.py"}).raise_for_status()

    assert _staged_names(repo) == ["sub/new.py"]
    assert not (repo / "new.py").exists()
    assert (sub / "new.py").read_text(encoding="utf-8") == "keep"


def test_revert_restores_both_ends_of_a_staged_rename_and_preserves_recreated_source(client, repo):
    _git(repo, "checkout", "HEAD", "--", "a.txt")
    (repo / "new.py").unlink()
    _git(repo, "mv", "a.txt", "moved.txt")

    client.post("/api/git/review/revert", json={"path": str(repo), "file": "moved.txt"}).raise_for_status()

    assert not (repo / "moved.txt").exists()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "one\ntwo\n"
    assert _staged_names(repo) == []

    # Recreated source keeps its working-tree content.
    _git(repo, "mv", "a.txt", "moved.txt")
    (repo / "a.txt").write_text("recreated\n", encoding="utf-8")

    client.post("/api/git/review/revert", json={"path": str(repo), "file": "moved.txt"}).raise_for_status()

    assert not (repo / "moved.txt").exists()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "recreated\n"
    assert _staged_names(repo) == []

    # Hardlink and symlink recreated sources pointing at the destination must also be preserved.
    _git(repo, "checkout", "HEAD", "--", "a.txt")
    _git(repo, "mv", "a.txt", "moved.txt")
    (repo / "moved.txt").write_text("hardlinked-edit\n", encoding="utf-8")
    os.link(repo / "moved.txt", repo / "a.txt")
    client.post("/api/git/review/revert", json={"path": str(repo), "file": "moved.txt"}).raise_for_status()
    assert not (repo / "moved.txt").exists()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "hardlinked-edit\n"

    _git(repo, "checkout", "HEAD", "--", "a.txt")
    _git(repo, "mv", "a.txt", "moved.txt")
    (repo / "a.txt").symlink_to("moved.txt")
    client.post("/api/git/review/revert", json={"path": str(repo), "file": "moved.txt"}).raise_for_status()
    assert not (repo / "moved.txt").exists()
    assert (repo / "a.txt").is_symlink()

    # On a case-sensitive filesystem, recreating a case-differing source must also be preserved.
    (repo / "a.txt").unlink()
    _git(repo, "checkout", "HEAD", "--", "a.txt")
    _git(repo, "mv", "a.txt", "A.txt")
    if not (repo / "a.txt").exists():
        (repo / "a.txt").write_text("case-recreated\n", encoding="utf-8")
        client.post("/api/git/review/revert", json={"path": str(repo), "file": "A.txt"}).raise_for_status()
        assert not (repo / "A.txt").exists()
        assert (repo / "a.txt").read_text(encoding="utf-8") == "case-recreated\n"


@pytest.mark.parametrize("target", ["foo", None])
def test_revert_flattened_rename(client, repo, target):
    folder = repo / "foo"
    folder.mkdir()
    (folder / "foo").write_text("original", encoding="utf-8")
    _git(repo, "add", "foo/foo")
    _git(repo, "commit", "-qm", "nested")
    (folder / "foo").rename(repo / "temp")
    folder.rmdir()
    (repo / "temp").rename(folder)
    _git(repo, "add", "-A", "--", "foo")
    result = client.post("/api/git/review/revert", json={"path": str(repo), "file": target})
    assert result.status_code == 200, result.text
    assert (folder / "foo").read_text(encoding="utf-8") == "original"
    assert _staged_names(repo) == []


@pytest.mark.platforms("posix")
def test_revert_preserves_symlink_at_rename_parent(client, repo):
    parent = repo / "run"
    parent.mkdir()
    (parent / "a").write_text("original", encoding="utf-8")
    _git(repo, "add", "run/a")
    _git(repo, "commit", "-qm", "nested")
    _git(repo, "mv", "run/a", "a")
    parent.rmdir()
    (repo / "other").mkdir()
    parent.symlink_to("other", target_is_directory=True)
    result = client.post("/api/git/review/revert", json={"path": str(repo), "file": "a"})
    assert parent.is_symlink()
    assert result.status_code == 400


def test_revert_all_keeps_ignored_children_of_replaced_file(client, repo):
    (repo / ".gitignore").write_text("*.ignored\n", encoding="utf-8")
    entry = repo / "conf"
    entry.write_text("staged", encoding="utf-8")
    _git(repo, "add", "conf", ".gitignore")
    _git(repo, "commit", "-qm", "ignore local files", "--", ".gitignore")
    entry.unlink()
    entry.mkdir()
    (entry / "local.ignored").write_text("keep", encoding="utf-8")

    client.post("/api/git/review/revert", json={"path": str(repo), "file": None}).raise_for_status()
    assert (entry / "local.ignored").exists()


def test_revert_rename_keeps_file_at_source_parent(client, repo):
    (repo / "run").mkdir()
    (repo / "run" / "a").write_text("original", encoding="utf-8")
    _git(repo, "add", "run/a")
    _git(repo, "commit", "-qm", "nested file")
    _git(repo, "mv", "run/a", "a")
    (repo / "run").rmdir()
    (repo / "run").write_text("keep", encoding="utf-8")

    result = client.post("/api/git/review/revert", json={"path": str(repo), "file": "a"})
    assert result.status_code == 400
    assert (repo / "run").read_text(encoding="utf-8") == "keep"
    assert (repo / "a").exists()


def test_revert_restores_staged_rename_from_subdirectory_with_diff_relative(client, repo):
    sub = repo / "sub"
    sub.mkdir()
    (sub / "old.txt").write_text("nested\n", encoding="utf-8")
    _git(repo, "add", "sub/old.txt")
    _git(repo, "commit", "-qm", "add nested")
    _git(repo, "config", "diff.relative", "true")
    _git(repo, "mv", "sub/old.txt", "sub/new.txt")

    client.post("/api/git/review/revert", json={"path": str(sub), "file": "sub/new.txt"}).raise_for_status()

    assert not (sub / "new.txt").exists()
    assert (sub / "old.txt").read_text(encoding="utf-8") == "nested\n"
    assert _staged_names(repo) == []


def test_revert_all_refuses_while_merge_or_sequencer_is_in_progress(client, repo):
    (repo / "incoming.txt").write_text("theirs\n", encoding="utf-8")
    _git(repo, "add", "incoming.txt")
    (repo / ".git" / "MERGE_HEAD").write_text("0" * 40 + "\n", encoding="utf-8")

    refused = client.post("/api/git/review/revert", json={"path": str(repo), "file": None})
    assert refused.status_code == 400
    assert "in progress" in refused.json()["detail"]
    assert (repo / "incoming.txt").exists()

    (repo / ".git" / "MERGE_HEAD").unlink()
    (repo / ".git" / "sequencer").mkdir()

    refused_seq = client.post("/api/git/review/revert", json={"path": str(repo), "file": None})
    assert refused_seq.status_code == 400
    assert "in progress" in refused_seq.json()["detail"]
    assert (repo / "incoming.txt").exists()


def test_revert_reports_a_git_failure_instead_of_succeeding(client, repo):
    (Path(repo) / ".git" / "index.lock").write_text("", encoding="utf-8")

    refused = client.post("/api/git/review/revert", json={"path": str(repo), "file": None})

    assert refused.status_code == 400
    assert "index.lock" in refused.json()["detail"]
    assert (Path(repo) / "a.txt").read_text(encoding="utf-8") == "one\ntwo\nthree\n"


def test_worktree_add_refuses_a_full_disk_with_507_until_told_to_ignore_it(client, repo):
    from hermes_constants import get_hermes_home
    # A margin no disk has: the real free space of the test disk is always short of it.
    (get_hermes_home() / "config.yaml").write_text("worktree_min_free_gb: 1000000\n", encoding="utf-8")

    refused = client.post("/api/git/worktree/add", json={"path": str(repo), "name": "full"})
    assert refused.status_code == 507
    detail = refused.json()["detail"]
    assert detail["code"] == "worktree_low_disk"
    assert detail["need_bytes"] == detail["floor_bytes"] + 2 * detail["checkout_bytes"] > detail["free_bytes"]
    assert {"message", "path"} <= detail.keys()
    assert not (repo / ".worktrees" / "full").exists()

    added = client.post("/api/git/worktree/add", json={"path": str(repo), "name": "full", "ignoreDiskSpace": True})
    assert added.status_code == 200
    assert Path(added.json()["path"]).is_dir()


def test_worktree_add_initializes_plain_folder(client, tmp_path):
    folder = tmp_path / "plain-project"
    folder.mkdir()
    (folder / "notes.txt").write_text("not committed\n", encoding="utf-8")

    added = client.post(
        "/api/git/worktree/add", json={"path": str(folder), "branch": "feature/plain"}
    ).json()

    assert added["branch"] == "feature/plain"
    assert Path(added["path"]).is_dir()
    assert (folder / ".git").exists()
    _git(folder, "rev-parse", "--verify", "HEAD")

    status = client.get("/api/git/status", params={"path": str(folder)}).json()
    assert status["branch"] == status["defaultBranch"]
    assert status["branch"]
    # Existing files are not silently committed by repo initialization.
    assert any(file["path"] == "notes.txt" and file["untracked"] for file in status["files"])




def test_git_endpoints_require_auth(repo):
    unauth = TestClient(web_server.app)

    assert unauth.get("/api/git/status", params={"path": str(repo)}).status_code == 401
    assert unauth.post("/api/git/review/stage", json={"path": str(repo)}).status_code == 401


# ── remote-gateway worktree parity (#81724) ─────────────────────────────────
# The desktop's Electron git ops learned remote-branch conversion and
# no-upstream-tracking base branching; the backend REST mirror (what a remote
# gateway serves) must behave identically or worktree flows break exactly and
# only on remote connections.


@pytest.fixture
def repo_with_remote(tmp_path):
    """A committed repo with an `origin` remote carrying main + a feature
    branch that has NO local head (the teammate-branch case)."""
    origin = tmp_path / "origin.git"
    origin.mkdir()
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True, capture_output=True)

    root = tmp_path / "clone"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    _git(root, "remote", "add", "origin", str(origin))
    _git(root, "push", "-q", "origin", "main")
    _git(root, "branch", "feature")
    _git(root, "push", "-q", "origin", "feature")
    _git(root, "branch", "-D", "feature")
    _git(root, "fetch", "-q", "origin")
    return root


def test_branches_include_remote_tracking_refs(client, repo_with_remote):
    branches = client.get(
        "/api/git/branches", params={"path": str(repo_with_remote)}
    ).json()["branches"]
    by_name = {branch["name"]: branch for branch in branches}

    # A teammate's branch (no local head) is reachable, flagged as remote.
    assert "origin/feature" in by_name
    assert by_name["origin/feature"]["isRemote"] is True
    assert by_name["origin/feature"]["checkedOut"] is False
    assert by_name["origin/feature"]["worktreePath"] is None

    # Locals carry the flag too, and shadowed remotes/HEAD aliases are noise.
    assert by_name["main"]["isRemote"] is False
    assert "origin/main" not in by_name
    assert all(not branch["name"].endswith("/HEAD") for branch in branches)


def test_worktree_add_existing_remote_branch_tracks_not_detaches(client, repo_with_remote):
    added = client.post(
        "/api/git/worktree/add",
        json={"path": str(repo_with_remote), "existingBranch": "origin/feature"},
    ).json()

    # A remote-tracking ref cannot be checked out directly — the mirror must
    # create the local tracking branch, like `git switch feature` would.
    assert added["branch"] == "feature"
    tree = Path(added["path"])
    assert tree.is_dir()

    head = subprocess.run(
        ["git", "symbolic-ref", "--short", "HEAD"],
        cwd=tree, check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert head == "feature"  # NOT detached

    upstream = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "feature@{upstream}"],
        cwd=tree, check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert upstream == "origin/feature"
    # Registered for the periodic sweep like every other worktree-creation path.
    from hermes_cli.worktree_registry import registered_repos
    assert os.path.realpath(repo_with_remote) in registered_repos()


def test_worktree_add_from_origin_base_does_not_track(client, repo_with_remote):
    added = client.post(
        "/api/git/worktree/add",
        json={"path": str(repo_with_remote), "branch": "fresh", "base": "origin/main"},
    ).json()
    assert added["branch"] == "fresh"

    # Branching off origin/main must yield a standalone local branch, not one
    # silently wired to the remote's upstream (parity with the Electron op).
    probe = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "fresh@{upstream}"],
        cwd=repo_with_remote, capture_output=True, text=True,
        check=False,
    )
    assert probe.returncode != 0


def _out(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


_IDENT = ("-c", "user.email=t@example.com", "-c", "user.name=Test")


def _seed_origin(tmp_path):
    """A bare origin whose `main` and `feature` sit one commit past tag `v0`, plus the work
    repo that pushed it."""
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main", "--bare")
    work = tmp_path / "seed"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    _git(work, *_IDENT, "commit", "-q", "--allow-empty", "-m", "c1")
    _git(work, "tag", "v0")
    _git(work, *_IDENT, "commit", "-q", "--allow-empty", "-m", "c2")
    _git(work, "branch", "feature")
    _git(work, "push", "-q", str(origin), "main", "feature", "v0")
    return origin, work, _out(work, "rev-parse", "HEAD")


def _narrow_clone(tmp_path, *, seed_tracking_ref=False):
    """A tag-pinned narrow clone (--single-branch --branch <tag>) whose remote.origin.fetch
    maps only the tag, the shape older installers made (#125686)."""
    origin, _, tip = _seed_origin(tmp_path)
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--single-branch", "--branch", "v0", str(origin), str(clone))
    if seed_tracking_ref:
        _git(clone, "fetch", "-q", "origin", "+refs/heads/feature:refs/remotes/origin/feature")
    return clone, tip


def _normal_clone(tmp_path):
    origin, _, tip = _seed_origin(tmp_path)
    clone = tmp_path / "normal"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    return clone, tip


def _fetch_config(clone):
    return _out(clone, "config", "--get-all", "remote.origin.fetch")


def test_worktree_add_from_origin_base_on_tag_pinned_clone(tmp_path):
    """``git fetch origin main`` on a tag-only refspec writes FETCH_HEAD and leaves
    ``origin/main`` missing, so ``worktree add`` died with invalid reference."""
    clone, tip = _narrow_clone(tmp_path)
    from hermes_cli.web_git import worktree_add

    added = worktree_add(str(clone), {"base": "origin/main", "name": "x"})

    assert _out(added["path"], "rev-parse", "HEAD") == tip
    upstream = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", f"{added['branch']}@{{upstream}}"],
        cwd=clone, capture_output=True, text=True,
        check=False,
    )
    assert upstream.returncode != 0


@pytest.mark.parametrize(
    "seed_tracking_ref", [False, True], ids=["tracking-ref-missing", "tracking-ref-present"],
)
def test_worktree_add_existing_branch_on_tag_pinned_clone_tracks_remote(client, tmp_path, seed_tracking_ref):
    """Missing ref: "origin/feature" used to be read as a local branch name. Present ref:
    `--track` still cannot wire upstream through a tag-only fetch refspec."""
    clone, tip = _narrow_clone(tmp_path, seed_tracking_ref=seed_tracking_ref)

    added = client.post(
        "/api/git/worktree/add", json={"path": str(clone), "existingBranch": "origin/feature"},
    ).json()

    assert added["branch"] == "feature"
    assert _out(added["path"], "rev-parse", "HEAD") == tip  # the remote feature, not tag v0
    assert _out(added["path"], "rev-parse", "--abbrev-ref", "feature@{upstream}") == "origin/feature"


@pytest.mark.parametrize("clone_of", [_narrow_clone, _normal_clone], ids=["narrow", "normal"])
def test_worktree_add_missing_remote_branch_leaves_fetch_config_alone(client, tmp_path, clone_of):
    """A configured refspec whose source is missing makes every later plain `git fetch`
    fail, so a typo'd "origin/<branch>" must never be registered on the remote."""
    clone, _ = clone_of(tmp_path)
    before = _fetch_config(clone)

    resp = client.post(
        "/api/git/worktree/add", json={"path": str(clone), "existingBranch": "origin/typo"},
    )

    assert resp.status_code != 200
    assert _fetch_config(clone) == before
    _git(clone, "fetch", "-q")


def test_worktree_add_existing_branch_on_normal_clone_adds_no_fetch_refspec(client, tmp_path):
    clone, _ = _normal_clone(tmp_path)
    before = _fetch_config(clone)

    added = client.post(
        "/api/git/worktree/add", json={"path": str(clone), "existingBranch": "origin/feature"},
    ).json()

    assert added["branch"] == "feature"
    assert _fetch_config(clone) == before


def test_worktree_add_local_slash_branch_named_like_a_remote_stays_local(client, tmp_path):
    """A local "origin/feature" branch must be checked out as itself, not swapped for a
    new `feature` tracking the remote branch of the same name."""
    clone, tip = _narrow_clone(tmp_path)
    _git(clone, "branch", "origin/feature")
    local = _out(clone, "rev-parse", "origin/feature")
    assert local != tip

    added = client.post(
        "/api/git/worktree/add", json={"path": str(clone), "existingBranch": "origin/feature"},
    ).json()

    assert added["branch"] == "origin/feature"
    assert _out(added["path"], "rev-parse", "HEAD") == local
    assert _out(clone, "for-each-ref", "refs/remotes") == ""  # never went to the network


def test_worktree_add_glob_base_is_not_fetched(tmp_path):
    """`base` comes from the API; inside a refspec "origin/*" would fetch every branch."""
    clone, _ = _narrow_clone(tmp_path)
    from hermes_cli.web_git import worktree_add

    with pytest.raises(RuntimeError):
        worktree_add(str(clone), {"base": "origin/*", "name": "glob"})

    assert _out(clone, "for-each-ref", "refs/remotes") == ""


def test_worktree_add_base_refreshes_valid_branch_names_the_sanitizer_would_rewrite(tmp_path):
    """"fix+1" is a valid branch the sanitizer rewrites; its base must still be fetched."""
    origin, seed, _ = _seed_origin(tmp_path)
    _git(seed, "branch", "fix+1")
    _git(seed, "push", "-q", str(origin), "fix+1")
    clone = tmp_path / "normal"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    _git(seed, *_IDENT, "commit", "-q", "--allow-empty", "-m", "moved after the clone")
    _git(seed, "push", "-q", str(origin), "HEAD:fix+1")
    from hermes_cli.web_git import worktree_add

    added = worktree_add(str(clone), {"base": "origin/fix+1", "name": "x"})

    assert _out(added["path"], "rev-parse", "HEAD") == _out(seed, "rev-parse", "HEAD")


_DIFF_ROUTES = ["/api/git/review/diff", "/api/git/file-diff"]
_KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nSECRET-KEY-BODY\n"


@pytest.fixture
def fake_ssh_key(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    key = home / ".ssh" / "id_ed25519"
    key.write_text(_KEY, encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    return key


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_refuses_credential_file_outside_repo(client, repo, fake_ssh_key, route):
    resp = client.get(route, params={"path": str(repo), "file": str(fake_ssh_key)})
    assert resp.status_code == 403
    assert "SECRET-KEY-BODY" not in resp.text


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_refuses_symlink_to_credential_file(client, repo, fake_ssh_key, route):
    (repo / "link").symlink_to(fake_ssh_key)
    resp = client.get(route, params={"path": str(repo), "file": "link"})
    assert resp.status_code == 403
    assert "SECRET-KEY-BODY" not in resp.text


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_serves_ordinary_tracked_modification(client, repo, route):
    resp = client.get(route, params={"path": str(repo), "file": "a.txt"})
    assert resp.status_code == 200
    assert "+three" in resp.json()["diff"]


@pytest.fixture
def outside_file(tmp_path):
    """An ordinary (non-credential) file beside the repository, not in it."""
    outside = tmp_path / "notes.txt"
    outside.write_text("OUTSIDE-REPO-BODY\n", encoding="utf-8")
    return outside


@pytest.mark.parametrize("route", _DIFF_ROUTES)
@pytest.mark.parametrize("spelling", ["absolute", "dotdot"])
def test_diff_route_refuses_file_outside_repo(client, repo, outside_file, route, spelling):
    file = str(outside_file) if spelling == "absolute" else "../notes.txt"
    resp = client.get(route, params={"path": str(repo), "file": file})
    assert resp.status_code == 403
    assert "OUTSIDE-REPO-BODY" not in resp.text


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_refuses_in_repo_symlink_leaving_repo(client, repo, outside_file, route):
    (repo / "notes-link").symlink_to(outside_file)
    resp = client.get(route, params={"path": str(repo), "file": "notes-link"})
    assert resp.status_code == 403
    assert "OUTSIDE-REPO-BODY" not in resp.text


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_refuses_sibling_repository_file(client, repo, tmp_path, route):
    sibling = tmp_path / "repo-sibling"
    sibling.mkdir()
    (sibling / "b.py").write_text("SIBLING-BODY\n", encoding="utf-8")
    resp = client.get(route, params={"path": str(repo), "file": "../repo-sibling/b.py"})
    assert resp.status_code == 403
    assert "SIBLING-BODY" not in resp.text


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_refuses_sensitive_file_inside_repo(client, repo, route):
    (repo / ".env").write_text("TOKEN=IN-REPO-SECRET\n", encoding="utf-8")
    resp = client.get(route, params={"path": str(repo), "file": ".env"})
    assert resp.status_code == 403
    assert "IN-REPO-SECRET" not in resp.text


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_serves_repo_files_from_a_subdirectory(client, repo, route):
    sub = repo / "pkg"
    sub.mkdir()
    (sub / "mod.py").write_text("print('in sub')\n", encoding="utf-8")
    tracked = client.get(route, params={"path": str(sub), "file": "../a.txt"})
    assert tracked.status_code == 200
    assert "+three" in tracked.json()["diff"]
    untracked = client.get(route, params={"path": str(sub), "file": "mod.py"})
    assert untracked.status_code == 200
    assert "+print('in sub')" in untracked.json()["diff"]


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_serves_untracked_file_and_in_repo_symlink(client, repo, route):
    (repo / "a-link").symlink_to(repo / "a.txt")
    linked = client.get(route, params={"path": str(repo), "file": "a-link"})
    assert linked.status_code == 200
    assert "+three" in linked.json()["diff"]
    untracked = client.get(route, params={"path": str(repo), "file": "new.py"})
    assert untracked.status_code == 200
    assert "+print(2)" in untracked.json()["diff"]


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_serves_linked_worktree_file(client, repo, tmp_path, route):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "second")
    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", str(wt))
    (wt / "a.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    ok = client.get(route, params={"path": str(wt), "file": "a.txt"})
    assert ok.status_code == 200
    assert "+four" in ok.json()["diff"]
    # The main checkout is outside the linked worktree's root.
    assert client.get(route, params={"path": str(wt), "file": str(repo / "a.txt")}).status_code == 403


@pytest.mark.parametrize("route", _DIFF_ROUTES)
def test_diff_route_off_a_repository_stays_in_the_directory(client, tmp_path, outside_file, route):
    plain = tmp_path / "plain"
    plain.mkdir()
    resp = client.get(route, params={"path": str(plain), "file": "../notes.txt"})
    assert resp.status_code == 403
    assert "OUTSIDE-REPO-BODY" not in resp.text


@pytest.mark.parametrize("route", _DIFF_ROUTES)
@pytest.mark.parametrize("spelling", ["in-repo", "through-store"])
def test_diff_route_refuses_credential_store_relocated_into_repo(client, repo, tmp_path, monkeypatch, route, spelling):
    # ~/.ssh is a link to <repo>/keys: the key's resolved path names no credential directory.
    keys = repo / "keys"
    keys.mkdir()
    (keys / "id_ed25519").write_text(_KEY, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".ssh").symlink_to(keys)
    monkeypatch.setenv("HOME", str(home))
    file = "keys/id_ed25519" if spelling == "in-repo" else str(home / ".ssh" / "id_ed25519")
    resp = client.get(route, params={"path": str(repo), "file": file})
    assert resp.status_code == 403
    assert "SECRET-KEY-BODY" not in resp.text


@pytest.fixture
def repo_with_many_remotes(tmp_path):
    """A repo with old main + checked-old worktree, 4 newer local heads, 250 newer remote refs, and old remote refs."""
    root = tmp_path / "many"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    _git(root, "add", "-A")
    old_env = {**os.environ, "GIT_AUTHOR_DATE": "1600000000 +0000", "GIT_COMMITTER_DATE": "1600000000 +0000"}
    subprocess.run(["git", *_IDENT, "commit", "-qm", "old-main"], cwd=root, env=old_env, check=True)
    old_sha = _out(root, "rev-parse", "HEAD")

    wt = tmp_path / "many-wt"
    _git(root, "worktree", "add", "-q", "-b", "checked-old", str(wt))

    new_env = {**os.environ, "GIT_AUTHOR_DATE": "1700000000 +0000", "GIT_COMMITTER_DATE": "1700000000 +0000"}
    subprocess.run(["git", *_IDENT, "commit", "-q", "--allow-empty", "-m", "newer"], cwd=wt, env=new_env, check=True)
    new_sha = _out(wt, "rev-parse", "HEAD")
    # Re-pin checked-old back to the old commit so both main and checked-old sort behind newer local & remote refs.
    _git(wt, "reset", "-q", "--hard", old_sha)

    cmds = [f"create refs/heads/local-new-{i:02d} {new_sha}" for i in range(4)]
    cmds.append(f"create refs/remotes/origin/main {old_sha}")
    for i in range(250):
        cmds.append(f"create refs/remotes/origin/feat-{i:03d} {new_sha}")
    # Old exact target + newer longer name sharing it as a prefix to test exact-match priority under limit=1.
    cmds.append(f"create refs/remotes/origin/exact-target {old_sha}")
    cmds.append(f"create refs/remotes/origin/exact-target-extra {new_sha}")
    cmds.append(f"create refs/remotes/fork/special-target {old_sha}")
    subprocess.run(["git", "update-ref", "--stdin"], cwd=root, input=("\n".join(cmds) + "\n").encode(), check=True)
    _git(root, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    return root


def test_branches_and_base_branches_cap_remotes_by_default_and_preserve_locals_and_pins(client, repo_with_many_remotes):
    from hermes_cli import web_git

    full_br = web_git.branch_list(str(repo_with_many_remotes))
    r_br = client.get("/api/git/branches", params={"path": str(repo_with_many_remotes)})
    assert r_br.status_code == 200
    body_br = r_br.json()
    # Default keeps all 6 local heads + 200 newest remotes = 206 rows, preserving relative order.
    assert len(body_br["branches"]) == 206
    assert body_br["truncated"] is True
    assert body_br["total"] == len(full_br)
    names_br = [b["name"] for b in body_br["branches"]]
    assert {"main", "checked-old", "local-new-00"}.issubset(names_br)
    assert "fork/special-target" not in names_br
    # Order matches original relative order in full_br (no hoisting).
    full_br_pos = {b["name"]: i for i, b in enumerate(full_br)}
    assert [full_br_pos[n] for n in names_br] == sorted(full_br_pos[n] for n in names_br)

    # Explicit limit=2 forces pinning to rescue old main (isDefault) and checked-old (checkedOut) behind 4 newer locals.
    pinned_br = client.get("/api/git/branches", params={"path": str(repo_with_many_remotes), "limit": 2}).json()
    assert {b["name"] for b in pinned_br["branches"]} == {"main", "checked-old"}
    assert pinned_br["truncated"] is True
    # limit=1 prioritizes isDefault (main) over checkedOut (checked-old).
    one_br = client.get("/api/git/branches", params={"path": str(repo_with_many_remotes), "limit": 1}).json()
    assert [b["name"] for b in one_br["branches"]] == ["main"]

    full_base = web_git.base_branch_list(str(repo_with_many_remotes))
    r_base = client.get("/api/git/base-branches", params={"path": str(repo_with_many_remotes)})
    assert r_base.status_code == 200
    body_base = r_base.json()
    assert len(body_base["branches"]) == 207  # 6 local heads + pinned origin/main + 200 remotes
    assert body_base["truncated"] is True
    assert body_base["total"] == len(full_base)
    names_base = [b["name"] for b in body_base["branches"]]
    assert {"main", "checked-old", "origin/main"}.issubset(names_base)
    assert "fork/special-target" not in names_base
    default_rows = [b for b in body_base["branches"] if b["isDefault"]]
    assert len(default_rows) == 1 and default_rows[0]["name"] == "origin/main"


def test_branches_and_base_branches_support_query_boundaries_and_strict_limit(client, repo_with_many_remotes, tmp_path):
    from hermes_cli import web_git

    for route in ("/api/git/branches", "/api/git/base-branches"):
        # Search finds an old remote branch beyond the default cap and never forces non-matching pins.
        hit = client.get(route, params={"path": str(repo_with_many_remotes), "query": "  FORK/SPECIAL-TARGET  "})
        assert hit.status_code == 200
        data = hit.json()
        assert [b["name"] for b in data["branches"]] == ["fork/special-target"]
        assert data["total"] == 1
        assert data["truncated"] is False

        # Exact match wins under limit=1 even when a newer longer branch shares the prefix (total=2, truncated=True).
        exact = client.get(route, params={"path": str(repo_with_many_remotes), "query": "origin/exact-target", "limit": 1})
        assert exact.status_code == 200
        exact_data = exact.json()
        assert [b["name"] for b in exact_data["branches"]] == ["origin/exact-target"]
        assert exact_data["total"] == 2
        assert exact_data["truncated"] is True

        # Whitespace-only query behaves like unfiltered default (pins preserved).
        ws = client.get(route, params={"path": str(repo_with_many_remotes), "query": "   "})
        assert ws.status_code == 200
        assert ws.json()["truncated"] is True

        # Exact boundary: limit == total gives truncated=False; limit == total - 1 gives truncated=True.
        total = ws.json()["total"]
        at_cap = client.get(route, params={"path": str(repo_with_many_remotes), "limit": total}).json()
        assert len(at_cap["branches"]) == total and at_cap["truncated"] is False
        under_cap = client.get(route, params={"path": str(repo_with_many_remotes), "limit": total - 1}).json()
        assert len(under_cap["branches"]) == total - 1 and under_cap["truncated"] is True

        # Non-matching query returns empty without forcing pinned rows.
        miss = client.get(route, params={"path": str(repo_with_many_remotes), "query": "no-such-branch-xyz"})
        assert miss.status_code == 200
        assert miss.json() == {"branches": [], "total": 0, "truncated": False}

        # Invalid limits and oversized query (>200 chars) fail closed with 422.
        for bad in (0, -1, 1001, "abc"):
            assert client.get(route, params={"path": str(repo_with_many_remotes), "limit": bad}).status_code == 422
        assert client.get(route, params={"path": str(repo_with_many_remotes), "query": "a" * 201}).status_code == 422

    # Unborn repo returns empty envelope on both routes.
    empty = tmp_path / "unborn"
    empty.mkdir()
    _git(empty, "init", "-q", "-b", "main")
    for route in ("/api/git/branches", "/api/git/base-branches"):
        resp = client.get(route, params={"path": str(empty)})
        assert resp.status_code == 200
        assert resp.json() == {"branches": [], "total": 0, "truncated": False}

    # Direct Python helper validation and case-sensitive exact-match priority / no-default fallback.
    for bad in (0, -1, 1001, True, False):
        with pytest.raises(ValueError):
            web_git._select_branches([{"name": "a"}], limit=bad)
    cs = web_git._select_branches([{"name": "foo-extra"}, {"name": "foo"}, {"name": "FOO"}], limit=1, query="FOO")
    assert [b["name"] for b in cs["branches"]] == ["FOO"] and cs["truncated"] is True
    no_def = web_git._select_branches([{"name": "first", "isDefault": False}, {"name": "second", "isDefault": False}], limit=1)
    assert [b["name"] for b in no_def["branches"]] == ["first"] and no_def["truncated"] is True
