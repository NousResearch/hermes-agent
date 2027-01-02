"""Cursor-paged ``projects.tree`` and ``projects.project_sessions`` (HADESK-355 / S4)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import git_probe, server
from tui_gateway.project_tree_paging import encode_cursor


def _rpc(method: str, params: dict | None = None) -> dict:
    resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
    assert resp is not None
    return resp


def _ok_rpc(method: str, params: dict | None = None) -> dict:
    resp = _rpc(method, params)
    assert "error" not in resp, resp.get("error")
    return resp["result"]


@pytest.fixture(autouse=True)
def _fast_git_probe(monkeypatch):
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


def _seed_chats(
    home: Path,
    count: int,
    *,
    cwd: str,
    prefix: str = "chat",
    base_ts: float = 1_700_000_000.0,
    tie_range: range = range(0),
    project_id: str | None = None,
    git_branch: str | None = "main",
    git_repo_root: str | None = None,
    pinned_indices: set[int] | None = None,
) -> list[str]:
    """Seed ``count`` desktop chats in ``home`` with known timestamps; returns ids newest-first."""
    pinned_indices = pinned_indices or set()
    ids_with_ts: list[tuple[float, str]] = []
    with open_persistence(profile_scope(home=home)) as db:
        for i in range(count):
            sid = f"{prefix}-{i:03d}"
            ts = base_ts + (500.0 if i in tie_range else float(i * 10))
            seed_session(db, sid, "desktop", cwd=cwd)
            raw_holder(db)._execute_write(
                lambda conn, sid=sid, ts=ts, i=i: conn.execute(
                    "UPDATE sessions SET started_at=?, last_activity_at=?, title=?, "
                    "git_branch=?, git_repo_root=?, project_id=?, pinned=? WHERE id=?",
                    (
                        ts,
                        ts,
                        f"Chat {prefix} #{i:03d}",
                        git_branch,
                        git_repo_root,
                        project_id,
                        1 if i in pinned_indices else 0,
                        sid,
                    ),
                )
            )
            seed_messages(db, sid, {"role": "user", "content": f"message body for {sid}"})
            raw_holder(db)._execute_write(
                lambda conn, sid=sid, ts=ts: conn.execute(
                    "UPDATE messages SET timestamp=? WHERE session_id=?",
                    (ts, sid),
                )
            )
            ids_with_ts.append((ts, sid))
    ids_with_ts.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [sid for _, sid in ids_with_ts]


def _bind_profiles(monkeypatch, tmp_path: Path, homes: dict[str, Path]) -> None:
    from hermes_cli import profiles as profiles_mod

    monkeypatch.setattr(profiles_mod, "profile_exists", lambda name: name in homes)
    monkeypatch.setattr(profiles_mod, "get_profile_dir", lambda name: homes[name])
    monkeypatch.setattr(profiles_mod, "_get_profiles_root", lambda: tmp_path / "profiles")
    monkeypatch.setattr(profiles_mod, "get_active_profile_name", lambda: "default")


def _serve_home(home: Path):
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        prev_home = server._hermes_home
        prev_db = server._db
        token = set_hermes_home_override(home)
        server._hermes_home = home
        server._db = None
        try:
            yield
        finally:
            if server._db is not None:
                with contextlib.suppress(Exception):
                    server._db.close()
            server._db = prev_db
            server._hermes_home = prev_home
            reset_hermes_home_override(token)

    return _ctx()


def test_client_capabilities_advertises_project_sessions_paging():
    result = _ok_rpc("client.capabilities", {"server_requests": True})
    assert result.get("project_sessions_paging") is True


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(("overview", "detail"), [({}, {}), ({"per_project_limit": 25}, {"limit": 25})])
def test_history_groups_offline_shares_without_contacting_them(monkeypatch, tmp_path, overview, detail):
    """A filesystem call can block before Git's timeout starts (#135644)."""
    home = tmp_path / "home"
    home.mkdir()
    _bind_profiles(monkeypatch, tmp_path, {"default": home})
    root = r"\\wsl.localhost\Fixture\work\repo"
    folder = "//files.example.invalid/team/notes"
    probes = []

    def guard(fn):
        def checked(path, *args, **kwargs):
            if str(path).replace("/", "\\").startswith("\\\\"):
                probes.append((fn.__name__, path))
                raise AssertionError("unexpected share lookup")
            return fn(path, *args, **kwargs)

        return checked

    for module, name in ((os.path, "realpath"), (os.path, "isdir"), (os, "stat"), (git_probe, "run_git")):
        monkeypatch.setattr(module, name, guard(getattr(module, name)))

    saved, = _seed_chats(home, 1, cwd=root + r"\src", prefix="saved", git_repo_root=root,
                         base_ts=1_600_000_000.0)
    notes, = _seed_chats(home, 1, cwd=folder, prefix="notes")
    missing, = _seed_chats(home, 1, cwd=str(tmp_path / "deleted"), prefix="missing")
    with _serve_home(home):
        tree = _ok_rpc("projects.tree", overview)
        for sid, expected in ((saved, root), (notes, folder)):
            node, = [p for p in tree["projects"] if sid in p["sessionIds"]]
            assert node["path"] == expected
            page = _ok_rpc("projects.project_sessions", {"project_id": node["id"], **detail})
            assert sid in page["project"]["sessionIds"]
        assert any(p["isNoProject"] and missing in p["sessionIds"] for p in tree["projects"])
        discovered = _ok_rpc("projects.discover_repos")["repos"]
        assert [(r["root"], r["sessions"], r["last_active"]) for r in discovered] == [(root, 1, 1_600_000_000.0)]
        # Only the host and share are case-insensitive. WSL can store both
        # work/repo and WORK/REPO on the same share.
        alternate = "//WSL.LOCALHOST/FIXTURE/work/repo"
        recorded = _ok_rpc("projects.record_repos", {"repos": [{"root": alternate, "label": "Cached"}]})
        assert [(r["root"], r["sessions"]) for r in recorded["repos"]] == [(root, 1)]
        window = _ok_rpc("projects.tree", {"session_limit": 1})
        older, = [p for p in window["projects"] if p["path"] == root]
        assert older["sessionIds"] == []
        assert older["sessionCount"] == 1
        assert older["lastActive"] == 1_600_000_000.0
        distinct = root.upper()
        recorded = _ok_rpc("projects.record_repos", {"repos": [{"root": distinct, "label": "Other"}]})
        assert {r["root"]: r["sessions"] for r in recorded["repos"]} == {root: 1, distinct: 0}
    assert not probes


@pytest.mark.platforms("windows")
def test_explicit_share_move_persists_checkout_for_offline_tree_and_drill_in(monkeypatch, tmp_path):
    """Arbitrary worktree names need Git metadata. An ordinary subfolder is not a linked checkout."""
    home = tmp_path / "home"
    home.mkdir()
    _bind_profiles(monkeypatch, tmp_path, {"default": home})
    common = "//files.example.invalid/team/repo"
    checkout = "//files.example.invalid/team/unrelated-name"
    # A Windows picker supplies an extended path, but Git reports a regular UNC checkout.
    workspace = r"\\?\UNC\files.example.invalid\team\unrelated-name\src"
    linked, = _seed_chats(home, 1, cwd=workspace, prefix="linked", git_branch=None)
    alternate = checkout.replace("files.example.invalid/team", "FILES.EXAMPLE.INVALID/TEAM").replace("/", "\\")
    alias, = _seed_chats(home, 1, cwd=alternate + r"\src", prefix="alias")
    main, = _seed_chats(home, 1, cwd=common + "/src", prefix="home", git_repo_root=common)
    older, = _seed_chats(home, 1, cwd=checkout + "/older/sub", prefix="older", git_repo_root=common)
    legacy_path = common + "-topic"
    internal = common + "/.worktrees/topic"
    nested = checkout + "/vendor/lib"
    inner, = _seed_chats(home, 1, cwd=nested, prefix="nested", git_repo_root=nested)
    inside, = _seed_chats(home, 1, cwd=internal + "/src", prefix="inside", git_repo_root=common)
    _seed_chats(home, 1, cwd=checkout + "/new", prefix="new", git_repo_root=common, base_ts=1_900_000_000.0)
    legacy, = _seed_chats(home, 1, cwd=legacy_path, prefix="legacy", git_repo_root=common)
    through_alias, = _seed_chats(home, 1, cwd=common + "/junction", prefix="junction", git_repo_root=common)
    task, = _seed_chats(home, 1, cwd=common + "/.worktrees/t_bad/pkg", prefix="task", git_repo_root=common)

    def probe(path, *args):
        assert path == workspace
        if "--show-current" in args:
            return "feature"
        if "--show-toplevel" in args:
            return checkout
        assert "--git-common-dir" in args
        return common + "/.git"

    with _serve_home(home), monkeypatch.context() as online:
        online.setattr(server, "_workspace_cwd", lambda _home, path: path)
        online.setattr(git_probe, "run_git", probe)
        moved = _ok_rpc("session.workspace.move", {"session_key": linked, "cwd": workspace})
        assert moved["git_repo_root"] == common
        db = server._get_db()
        assert db.sessions.get(linked).git_worktree_root == checkout
        assert git_probe.resolve(checkout + "/src") == {"repo_root": common, "worktree_root": checkout}
        db.sessions.update_cwd(alias, alternate + r"\src", "feature", common, git_worktree_root=alternate)
        db.sessions.update_cwd(through_alias, common + "/junction", "feature", common, git_worktree_root=checkout)
        db.sessions.update_cwd(task, common + "/.worktrees/t_bad/pkg", "task", common,
                               git_worktree_root=common + "/.worktrees/t_bad")

    git_probe.invalidate()
    probes = []
    monkeypatch.setattr(git_probe, "run_git", lambda path, *args: probes.append(path) or "")
    with _serve_home(home):
        for overview, detail in [({}, {}), ({"per_project_limit": 25}, {"limit": 25})]:
            tree = _ok_rpc("projects.tree", overview)
            node, = [p for p in tree["projects"] if p["path"] == common]
            assert set(node["sessionIds"]) == {main, linked, alias, task, older, legacy, through_alias, inside, "new-000"}
            assert any(p["path"] == nested and p["sessionIds"] == [inner] for p in tree["projects"])
            page = _ok_rpc("projects.project_sessions", {"project_id": node["id"], **detail})["project"]
            lanes = {g["path"]: g for g in page["repos"][0]["groups"]}
            assert lanes[common]["isMain"]
            assert lanes[common + "/.worktrees"]["isKanban"]
            lane, = [lanes[path] for path in (checkout, alternate) if path in lanes]
            assert not lane["isMain"]
            assert {s["id"] for s in lane["sessions"]} == {linked, alias, older, through_alias, "new-000"}
            assert not lanes[internal]["isMain"] and not lanes[internal]["isGit"]
            assert lanes[internal]["label"] == "topic"
            assert [s["id"] for s in lanes[internal]["sessions"]] == [inside]
            assert [s["id"] for s in lanes[common]["sessions"]] == [main]
            assert not lanes[legacy_path]["isMain"]
            assert not lanes[legacy_path]["isGit"]
            assert [s["id"] for s in lanes[legacy_path]["sessions"]] == [legacy]
        project = _ok_rpc("projects.project_sessions", {"project_id": node["id"], "session_limit": 1})["project"]
        assert project["sessionIds"] == ["new-000"]
        assert project["repos"][0]["groups"][0]["path"] == checkout
    assert not probes


def test_projects_tree_paged_returns_25_chats_exact_total_cursor_and_shrinks_payload(monkeypatch, tmp_path):
    home = tmp_path / "launch"
    home.mkdir()
    big_dir = tmp_path / "big-repo"
    small_dir = tmp_path / "small-repo"
    (big_dir / ".git").mkdir(parents=True)
    (small_dir / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        big_id = _ok_rpc("projects.create", {"name": "Big", "folders": [str(big_dir)]})["project"]["id"]
        small_id = _ok_rpc("projects.create", {"name": "Small", "folders": [str(small_dir)]})["project"]["id"]
        big_expected = _seed_chats(
            home, 80, cwd=str(big_dir), prefix="big", project_id=big_id, git_repo_root=str(big_dir)
        )
        small_expected = _seed_chats(
            home, 5, cwd=str(small_dir), prefix="small", project_id=small_id, git_repo_root=str(small_dir)
        )

        paged_tree = _ok_rpc("projects.tree", {"per_project_limit": 25})
        by_id = {p["id"]: p for p in paged_tree["projects"]}
        big = by_id[big_id]
        small = by_id[small_id]

        assert big["sessionCount"] == 80
        assert [s["id"] for s in big["previewSessions"]] == big_expected[:25]
        assert big["hasMore"] is True
        assert isinstance(big["nextCursor"], str) and big["nextCursor"]
        assert len(big["sessionIds"]) == 25

        assert small["sessionCount"] == 5
        assert [s["id"] for s in small["previewSessions"]] == small_expected
        assert small["hasMore"] is False
        assert small["nextCursor"] is None

        paged_drill = _ok_rpc("projects.project_sessions", {"project_id": big_id, "limit": 25})
        unpaged_drill = _ok_rpc("projects.project_sessions", {"project_id": big_id})
        paged_bytes = len(json.dumps(paged_drill).encode("utf-8"))
        unpaged_bytes = len(json.dumps(unpaged_drill).encode("utf-8"))
        assert paged_bytes < unpaged_bytes * 0.45, f"expected >55% shrink: {paged_bytes} vs {unpaged_bytes}"


def test_project_sessions_cursor_stable_across_ties_new_chats_and_snapshot_eviction(monkeypatch, tmp_path):
    home = tmp_path / "launch"
    home.mkdir()
    repo_dir = tmp_path / "repo"
    (repo_dir / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid = _ok_rpc("projects.create", {"name": "Stable", "folders": [str(repo_dir)]})["project"]["id"]
        expected = _seed_chats(
            home,
            60,
            cwd=str(repo_dir),
            prefix="s",
            tie_range=range(20, 35),
            project_id=pid,
            git_repo_root=str(repo_dir),
        )

        page1 = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25})["project"]
        ids1 = [s["id"] for r in page1["repos"] for g in r["groups"] for s in g["sessions"]]
        assert page1["sessionCount"] == 60
        assert ids1 == expected[:25]
        assert page1["hasMore"] is True
        cursor1 = page1["nextCursor"]
        assert cursor1

        # Insert 3 brand-new chats after page 1 was returned.
        new_ids = _seed_chats(
            home,
            3,
            cwd=str(repo_dir),
            prefix="fresh",
            base_ts=1_700_100_000.0,
            project_id=pid,
            git_repo_root=str(repo_dir),
        )

        page2 = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25, "cursor": cursor1})["project"]
        ids2 = [s["id"] for r in page2["repos"] for g in r["groups"] for s in g["sessions"]]
        assert ids2 == expected[25:50]
        assert set(ids1).isdisjoint(ids2)
        assert set(new_ids).isdisjoint(ids2)
        assert page2["hasMore"] is True
        cursor2 = page2["nextCursor"]
        assert cursor2

        # Force snapshot miss (simulates eviction/restart) before page 3.
        from tui_gateway import project_tree_paging

        project_tree_paging.clear_snapshots()

        page3 = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25, "cursor": cursor2})["project"]
        ids3 = [s["id"] for r in page3["repos"] for g in r["groups"] for s in g["sessions"]]
        assert ids3 == expected[50:]
        assert page3["hasMore"] is False
        assert page3["nextCursor"] is None
        assert page3["sessionCount"] == 63
        assert ids1 + ids2 + ids3 == expected


def test_paged_project_preserves_pinned_and_running_shelf_items(monkeypatch, tmp_path):
    home = tmp_path / "launch"
    home.mkdir()
    repo_dir = tmp_path / "repo"
    (repo_dir / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid = _ok_rpc("projects.create", {"name": "Shelf", "folders": [str(repo_dir)]})["project"]["id"]
        # Index 0 is oldest; index 59 is newest. Indices 2, 4, 6 are well outside newest 25.
        expected = _seed_chats(
            home,
            60,
            cwd=str(repo_dir),
            prefix="sh",
            project_id=pid,
            git_repo_root=str(repo_dir),
            pinned_indices={2},
        )
        db_pinned_id = "sh-002"
        client_pinned_id = "sh-004"
        running_id = "sh-006"
        leased_running_id = "sh-008"

        with open_persistence(profile_scope(home=home)) as db:
            db.coordination.try_acquire_turn_lease(
                session_id=leased_running_id,
                holder=f"canonical:{os.getpid()}:test",
                ttl_seconds=300.0,
            )

        with server._sessions_lock:
            server._sessions["live-rt-1"] = {
                "session_key": running_id,
                "running": True,
                "profile_home": str(home),
            }
        try:
            tree = _ok_rpc("projects.tree", {"per_project_limit": 25, "pinned_ids": [client_pinned_id]})
            node = next(p for p in tree["projects"] if p["id"] == pid)
            assert [s["id"] for s in node["previewSessions"]] == expected[:25]
            shelf_by_id = {s["id"]: s for s in node["shelfSessions"]}
            assert {db_pinned_id, client_pinned_id, running_id, leased_running_id} <= set(shelf_by_id)
            assert shelf_by_id[db_pinned_id]["pinned"] is True
            assert not shelf_by_id[db_pinned_id].get("is_running")
            assert shelf_by_id[running_id]["is_active"] is True
            assert shelf_by_id[running_id]["is_running"] is True
            assert shelf_by_id[leased_running_id]["is_active"] is True
            assert shelf_by_id[leased_running_id]["is_running"] is True
            assert all(not s.get("is_running") for s in node["previewSessions"])

            drill = _ok_rpc(
                "projects.project_sessions",
                {"project_id": pid, "limit": 25, "pinned_ids": [client_pinned_id]},
            )["project"]
            drill_shelf = {s["id"]: s for s in drill["shelfSessions"]}
            assert {db_pinned_id, client_pinned_id, running_id, leased_running_id} <= set(drill_shelf)
            assert drill["hasMore"] is True
            page2 = _ok_rpc(
                "projects.project_sessions",
                {"project_id": pid, "limit": 25, "cursor": drill["nextCursor"]},
            )["project"]
            ids2 = [s["id"] for r in page2["repos"] for g in r["groups"] for s in g["sessions"]]
            assert ids2 == expected[25:50]
            assert page2["shelfSessions"] == []
        finally:
            with server._sessions_lock:
                server._sessions.pop("live-rt-1", None)


def test_paged_project_preserves_repo_and_worktree_lanes_across_pages(monkeypatch, tmp_path):
    home = tmp_path / "launch"
    home.mkdir()
    repo_dir = tmp_path / "repo"
    wt_dir = tmp_path / "repo" / ".worktrees" / "feature-a"
    (repo_dir / ".git").mkdir(parents=True)
    wt_dir.mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    def _resolve(cwd: str):
        norm = str(cwd)
        if norm.startswith(str(wt_dir)):
            return {"repo_root": str(repo_dir), "worktree_root": str(wt_dir), "is_main": False}
        if norm.startswith(str(repo_dir)):
            return {"repo_root": str(repo_dir), "worktree_root": str(repo_dir), "is_main": True}
        return None

    monkeypatch.setattr(git_probe, "resolve", _resolve)

    with _serve_home(home):
        pid = _ok_rpc("projects.create", {"name": "MultiLane", "folders": [str(repo_dir)]})["project"]["id"]
        wt_ids = _seed_chats(
            home,
            5,
            cwd=str(wt_dir),
            prefix="wt",
            base_ts=1_700_000_000.0,
            project_id=pid,
            git_branch="feature-a",
            git_repo_root=str(repo_dir),
        )
        main_ids = _seed_chats(
            home,
            30,
            cwd=str(repo_dir),
            prefix="main",
            base_ts=1_700_010_000.0,
            project_id=pid,
            git_branch="main",
            git_repo_root=str(repo_dir),
        )

        p1 = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25})["project"]
        assert p1["sessionCount"] == 35
        # The paged node is rebuilt field by field; it must keep the declared folders (#164194).
        assert p1["folders"] == [str(repo_dir)]
        groups1 = {g["label"]: g for g in p1["repos"][0]["groups"]}
        assert "feature-a" in groups1
        assert groups1["feature-a"]["sessionCount"] == 5
        assert groups1["feature-a"]["sessions"] == []
        assert groups1["main"]["sessionCount"] == 30
        assert [s["id"] for s in groups1["main"]["sessions"]] == main_ids[:25]

        p2 = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25, "cursor": p1["nextCursor"]})[
            "project"
        ]
        groups2 = {g["label"]: g for g in p2["repos"][0]["groups"]}
        assert [s["id"] for s in groups2["main"]["sessions"]] == main_ids[25:]
        assert [s["id"] for s in groups2["feature-a"]["sessions"]] == wt_ids
        assert p2["hasMore"] is False


def test_paged_snapshots_isolated_per_profile(monkeypatch, tmp_path):
    launch_home = tmp_path / "launch"
    coder_home = tmp_path / "coder"
    launch_home.mkdir()
    coder_home.mkdir()
    shared_repo = tmp_path / "shared-repo"
    (shared_repo / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": launch_home, "coder": coder_home})

    with _serve_home(launch_home):
        launch_pid = _ok_rpc("projects.create", {"name": "LaunchProj", "folders": [str(shared_repo)]})["project"]["id"]
        coder_pid = _ok_rpc("projects.create", {"name": "CoderProj", "folders": [str(shared_repo)], "profile": "coder"})[
            "project"
        ]["id"]
        launch_ids = _seed_chats(
            launch_home, 35, cwd=str(shared_repo), prefix="l", project_id=launch_pid, git_repo_root=str(shared_repo)
        )
        coder_ids = _seed_chats(
            coder_home, 32, cwd=str(shared_repo), prefix="c", project_id=coder_pid, git_repo_root=str(shared_repo)
        )

        l1 = _ok_rpc("projects.project_sessions", {"project_id": launch_pid, "limit": 25})["project"]
        c1 = _ok_rpc("projects.project_sessions", {"project_id": coder_pid, "limit": 25, "profile": "coder"})["project"]
        assert l1["sessionCount"] == 35
        assert c1["sessionCount"] == 32
        assert all(s["profile"] == "default" for r in l1["repos"] for g in r["groups"] for s in g["sessions"])
        assert all(s["profile"] == "coder" for r in c1["repos"] for g in r["groups"] for s in g["sessions"])

        l2 = _ok_rpc("projects.project_sessions", {"project_id": launch_pid, "limit": 25, "cursor": l1["nextCursor"]})[
            "project"
        ]
        c2 = _ok_rpc(
            "projects.project_sessions",
            {"project_id": coder_pid, "limit": 25, "cursor": c1["nextCursor"], "profile": "coder"},
        )["project"]
        assert [s["id"] for r in l2["repos"] for g in r["groups"] for s in g["sessions"]] == launch_ids[25:]
        assert [s["id"] for r in c2["repos"] for g in r["groups"] for s in g["sessions"]] == coder_ids[25:]


def test_unpaged_legacy_calls_keep_full_shape_without_paging_keys(monkeypatch, tmp_path):
    home = tmp_path / "launch"
    home.mkdir()
    repo_dir = tmp_path / "repo"
    (repo_dir / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid = _ok_rpc("projects.create", {"name": "Legacy", "folders": [str(repo_dir)]})["project"]["id"]
        expected = _seed_chats(
            home, 40, cwd=str(repo_dir), prefix="leg", project_id=pid, git_repo_root=str(repo_dir)
        )

        tree = _ok_rpc("projects.tree", {"preview_limit": 3})
        node = next(p for p in tree["projects"] if p["id"] == pid)
        assert node["sessionCount"] == 40
        assert len(node["previewSessions"]) == 3
        assert len(node["sessionIds"]) == 40
        assert "hasMore" not in node
        assert "nextCursor" not in node
        assert "shelfSessions" not in node

        drill = _ok_rpc("projects.project_sessions", {"project_id": pid})["project"]
        drill_ids = [s["id"] for r in drill["repos"] for g in r["groups"] for s in g["sessions"]]
        assert drill_ids == expected
        assert "hasMore" not in drill
        assert "nextCursor" not in drill
        assert "shelfSessions" not in drill


def test_invalid_or_mismatched_cursor_returns_5063(monkeypatch, tmp_path):
    home = tmp_path / "launch"
    home.mkdir()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    (dir_a / ".git").mkdir(parents=True)
    (dir_b / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid_a = _ok_rpc("projects.create", {"name": "A", "folders": [str(dir_a)]})["project"]["id"]
        pid_b = _ok_rpc("projects.create", {"name": "B", "folders": [str(dir_b)]})["project"]["id"]
        _seed_chats(home, 30, cwd=str(dir_a), prefix="a", project_id=pid_a, git_repo_root=str(dir_a))
        _seed_chats(home, 30, cwd=str(dir_b), prefix="b", project_id=pid_b, git_repo_root=str(dir_b))

        bad = _rpc("projects.project_sessions", {"project_id": pid_a, "limit": 25, "cursor": "not-valid-base64!!!"})
        assert bad["error"]["code"] == 5063

        cursor_a = _ok_rpc("projects.project_sessions", {"project_id": pid_a, "limit": 25})["project"]["nextCursor"]
        wrong_project = _rpc("projects.project_sessions", {"project_id": pid_b, "limit": 25, "cursor": cursor_a})
        assert wrong_project["error"]["code"] == 5063


def test_truncated_tree_omits_has_more_so_older_project_chats_stay_reachable(monkeypatch, tmp_path):
    """When projects.tree hits its global session_limit cap, a project with <=limit rows in the
    truncated window must not report hasMore=False (which would skip projects.project_sessions)."""
    home = tmp_path / "launch"
    home.mkdir()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    (dir_a / ".git").mkdir(parents=True)
    (dir_b / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid_a = _ok_rpc("projects.create", {"name": "Busy", "folders": [str(dir_a)]})["project"]["id"]
        pid_b = _ok_rpc("projects.create", {"name": "Older", "folders": [str(dir_b)]})["project"]["id"]
        # Seed 30 older chats in B (base_ts=1_600_000_000) and 45 newer chats in A (base_ts=1_700_000_000).
        b_ids = _seed_chats(
            home,
            30,
            cwd=str(dir_b),
            prefix="oldb",
            base_ts=1_600_000_000.0,
            project_id=pid_b,
            git_repo_root=str(dir_b),
        )
        _seed_chats(
            home,
            45,
            cwd=str(dir_a),
            prefix="newa",
            base_ts=1_700_000_000.0,
            project_id=pid_a,
            git_repo_root=str(dir_a),
        )

        # Truncated global scan (session_limit=40 < 75 total sessions): all 30 of B fall outside the cap.
        tree = _ok_rpc("projects.tree", {"per_project_limit": 25, "session_limit": 40})
        node_a = next(p for p in tree["projects"] if p["id"] == pid_a)
        node_b = next(p for p in tree["projects"] if p["id"] == pid_b)
        assert node_a["hasMore"] is True
        # B must NOT claim hasMore=False while the global tree scan was truncated.
        assert node_b.get("hasMore") is None
        assert node_b.get("nextCursor") is None

        # Drilling into B uses the larger session_limit window and recovers all 30 chats across 2 pages.
        p1 = _ok_rpc("projects.project_sessions", {"project_id": pid_b, "limit": 25, "session_limit": 100})["project"]
        assert p1["sessionCount"] == 30
        assert p1["hasMore"] is True
        p1_ids = [s["id"] for r in p1["repos"] for g in r["groups"] for s in g["sessions"]]
        assert p1_ids == b_ids[:25]

        p2 = _ok_rpc(
            "projects.project_sessions",
            {"project_id": pid_b, "limit": 25, "cursor": p1["nextCursor"], "session_limit": 100},
        )["project"]
        p2_ids = [s["id"] for r in p2["repos"] for g in r["groups"] for s in g["sessions"]]
        assert p2_ids == b_ids[25:]
        assert p2["hasMore"] is False


def test_unchanged_project_keeps_identical_next_cursor_across_tree_refreshes(monkeypatch, tmp_path):
    """Unrelated activity in another project must not rotate an unchanged project's nextCursor."""
    home = tmp_path / "launch"
    home.mkdir()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    (dir_a / ".git").mkdir(parents=True)
    (dir_b / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid_a = _ok_rpc("projects.create", {"name": "A", "folders": [str(dir_a)]})["project"]["id"]
        pid_b = _ok_rpc("projects.create", {"name": "B", "folders": [str(dir_b)]})["project"]["id"]
        _seed_chats(home, 35, cwd=str(dir_a), prefix="a", project_id=pid_a, git_repo_root=str(dir_a))
        b_ids = _seed_chats(home, 35, cwd=str(dir_b), prefix="b", project_id=pid_b, git_repo_root=str(dir_b))

        tree1 = _ok_rpc("projects.tree", {"per_project_limit": 25})
        b1 = next(p for p in tree1["projects"] if p["id"] == pid_b)
        a1 = next(p for p in tree1["projects"] if p["id"] == pid_a)

        # Add a brand-new chat in A only; B is completely untouched.
        _seed_chats(
            home,
            1,
            cwd=str(dir_a),
            prefix="a_extra",
            base_ts=1_750_000_000.0,
            project_id=pid_a,
            git_repo_root=str(dir_a),
        )
        tree2 = _ok_rpc("projects.tree", {"per_project_limit": 25})
        b2 = next(p for p in tree2["projects"] if p["id"] == pid_b)
        a2 = next(p for p in tree2["projects"] if p["id"] == pid_a)

        # Unchanged B keeps byte-identical nextCursor; changed A rotates its cursor.
        assert b2["nextCursor"] == b1["nextCursor"]
        assert a2["nextCursor"] != a1["nextCursor"]

        # B's stable cursor still resolves page 2 cleanly via snapshot hit.
        p2 = _ok_rpc("projects.project_sessions", {"project_id": pid_b, "limit": 25, "cursor": b2["nextCursor"]})[
            "project"
        ]
        p2_ids = [s["id"] for r in p2["repos"] for g in r["groups"] for s in g["sessions"]]
        assert p2_ids == b_ids[25:]


def test_paged_tree_and_drill_in_scan_past_5000_sessions_without_truncation(monkeypatch, tmp_path):
    """Default paged projects.tree and projects.project_sessions cover >5,000 sessions without
    legacy 2,000/5,000 caps: totals are exact, oldest chat is reachable, and its turn lease
    surfaces in shelfSessions."""
    home = tmp_path / "launch"
    home.mkdir()
    repo_dir = tmp_path / "huge"
    (repo_dir / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid = _ok_rpc("projects.create", {"name": "Huge", "folders": [str(repo_dir)]})["project"]["id"]
        # Initialize state.db schema and put an active turn lease on the oldest chat (#00001).
        with open_persistence(profile_scope(home=home)) as db:
            assert db.coordination.try_acquire_turn_lease(
                session_id="huge-00001",
                holder=f"canonical:{os.getpid()}:active",
                ttl_seconds=120.0,
            )

        # Seed 5,005 sessions in one project (oldest is huge-00001, newest is huge-05005),
        # plus message rows on page-1 (#05005), shelf (#00001), and an unshown middle chat (#02500).
        conn = sqlite3.connect(str(home / "state.db"))
        try:
            base = 1_700_000_000.0
            conn.executemany(
                "INSERT INTO sessions (id, source, model, started_at, last_activity_at, title, "
                "message_count, tool_call_count, input_tokens, output_tokens, cwd, git_branch, "
                "git_repo_root, project_id, pinned, archived) "
                "VALUES (?, 'desktop', 'test-model', ?, ?, ?, 1, 0, 0, 0, ?, 'main', ?, ?, 0, 0)",
                [
                    (f"huge-{i:05d}", base + i, base + i, f"Chat #{i:05d}", str(repo_dir), str(repo_dir), pid)
                    for i in range(1, 5006)
                ],
            )
            conn.executemany(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                [
                    ("huge-05005", "newest page1 preview body", base + 5005),
                    ("huge-02500", "unshown middle preview body", base + 2500),
                    ("huge-00001", "oldest shelf preview body", base + 1),
                ],
            )
            conn.commit()
        finally:
            conn.close()

        from tui_gateway import project_tree_paging

        hydrated_batches: list[list[str]] = []
        orig_fetch = project_tree_paging._fetch_previews_for_db

        def _spy_fetch(server_mod, db, sids):
            hydrated_batches.append(list(sids))
            return orig_fetch(server_mod, db, sids)

        monkeypatch.setattr(project_tree_paging, "_fetch_previews_for_db", _spy_fetch)

        tree = _ok_rpc("projects.tree", {"per_project_limit": 25})
        node = next(p for p in tree["projects"] if p["id"] == pid)
        assert node["sessionCount"] == 5005
        assert node["hasMore"] is True
        assert [s["id"] for s in node["shelfSessions"]] == ["huge-00001"]
        # Returned page-1 and shelf rows receive real previews; only those 26 ids were hydrated.
        assert node["previewSessions"][0]["preview"] == "newest page1 preview body"
        assert node["shelfSessions"][0]["preview"] == "oldest shelf preview body"
        assert len(hydrated_batches) == 1
        assert len(hydrated_batches[0]) == 26
        assert "huge-02500" not in hydrated_batches[0]
        # Cached full-membership snapshot retains zero preview strings in memory.
        for slot in project_tree_paging._SNAPSHOTS.values():
            for snap in (slot.tree, slot.active_project):
                if snap is not None:
                    for entry in snap.projects.values():
                        assert all(not r.get("preview") for r in entry.ordered_sessions)

        # Keyset pagination starting right above the oldest 5 chats reaches huge-00001.
        tail_cursor = encode_cursor(pid, {"id": "huge-00006", "last_active": base + 6}, "stale")
        last_page = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25, "cursor": tail_cursor})[
            "project"
        ]
        last_ids = [s["id"] for r in last_page["repos"] for g in r["groups"] for s in g["sessions"]]
        assert last_ids == ["huge-00005", "huge-00004", "huge-00003", "huge-00002", "huge-00001"]
        assert last_page["hasMore"] is False
        assert last_page["sessionCount"] == 5005
        last_rows = [s for r in last_page["repos"] for g in r["groups"] for s in g["sessions"]]
        assert next(s for s in last_rows if s["id"] == "huge-00001")["preview"] == "oldest shelf preview body"


def test_off_page_compressed_conversation_skips_tip_preview_scan_until_paged(monkeypatch, tmp_path):
    """Compression-tip projection during full-membership paged scans must pass include_preview=False
    to the tip batch query so off-page compressed chats do not scan message previews until paged."""
    home = tmp_path / "launch"
    home.mkdir()
    repo_dir = tmp_path / "comp"
    (repo_dir / ".git").mkdir(parents=True)
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid = _ok_rpc("projects.create", {"name": "Compressed", "folders": [str(repo_dir)]})["project"]["id"]
        # Seed 30 newer chats so the compressed conversation sits strictly off page 1 (limit=25).
        _seed_chats(
            home,
            30,
            cwd=str(repo_dir),
            prefix="new",
            base_ts=1_700_010_000.0,
            project_id=pid,
            git_repo_root=str(repo_dir),
        )
        conn = sqlite3.connect(str(home / "state.db"))
        try:
            old_ts = 1_700_000_100.0
            conn.execute(
                "INSERT INTO sessions (id, source, model, started_at, ended_at, end_reason, last_activity_at, "
                "title, message_count, tool_call_count, input_tokens, output_tokens, cwd, git_branch, "
                "git_repo_root, project_id, pinned, archived) "
                "VALUES ('comp-root', 'desktop', 'test-model', ?, ?, 'compression', ?, 'Compressed Chat', "
                "2, 0, 10, 5, ?, 'main', ?, ?, 0, 0)",
                (old_ts, old_ts + 1, old_ts + 1, str(repo_dir), str(repo_dir), pid),
            )
            conn.execute(
                "INSERT INTO sessions (id, source, model, started_at, last_activity_at, parent_session_id, "
                "title, message_count, tool_call_count, input_tokens, output_tokens, cwd, git_branch, "
                "git_repo_root, project_id, pinned, archived) "
                "VALUES ('comp-tip', 'desktop', 'test-model', ?, ?, 'comp-root', NULL, "
                "2, 0, 10, 5, ?, 'main', ?, ?, 0, 0)",
                (old_ts + 2, old_ts + 3, str(repo_dir), str(repo_dir), pid),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES ('comp-tip', 'user', ?, ?)",
                ("compressed tip preview body", old_ts + 3),
            )
            conn.commit()
        finally:
            conn.close()

        from persistence.sqlite.conversation._store import session_list as session_list_mod
        from tui_gateway import project_tree_paging

        batch_calls: list[bool] = []
        orig_batch = session_list_mod._get_session_rich_rows_batch

        def _spy_batch(db, sids, compact_rows=False, *, include_preview=True):
            batch_calls.append(include_preview)
            return orig_batch(db, sids, compact_rows=compact_rows, include_preview=include_preview)

        monkeypatch.setattr(session_list_mod, "_get_session_rich_rows_batch", _spy_batch)

        tree = _ok_rpc("projects.tree", {"per_project_limit": 25})
        node = next(p for p in tree["projects"] if p["id"] == pid)
        assert node["sessionCount"] == 31
        assert batch_calls == [False]
        # Cached entry keeps empty preview for the off-page projected tip.
        for slot in project_tree_paging._SNAPSHOTS.values():
            if slot.tree and pid in slot.tree.projects:
                cached_tip = next(r for r in slot.tree.projects[pid].ordered_sessions if r["id"] == "comp-tip")
                assert cached_tip["preview"] == ""

        # Paging to page 2 hydrates the real tip preview on demand.
        p2 = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25, "cursor": node["nextCursor"]})[
            "project"
        ]
        p2_rows = [s for r in p2["repos"] for g in r["groups"] for s in g["sessions"]]
        assert next(s for s in p2_rows if s["id"] == "comp-tip")["preview"] == "compressed tip preview body"


def test_project_without_folders_sends_an_empty_folder_list(monkeypatch, tmp_path):
    # `folders: []` tells the desktop the project owns no folder. A missing field reads as
    # an older backend, and the desktop then lets filed chats' lanes claim a cwd (#164194).
    home = tmp_path / "launch"
    home.mkdir()
    outside = tmp_path / "me"
    outside.mkdir()
    _bind_profiles(monkeypatch, tmp_path, {"default": home})

    with _serve_home(home):
        pid = _ok_rpc("projects.create", {"name": "Notes"})["project"]["id"]
        _seed_chats(home, 2, cwd=str(outside), prefix="notes", project_id=pid)

        tree = _ok_rpc("projects.tree", {"per_project_limit": 25})
        node = next(p for p in tree["projects"] if p["id"] == pid)
        drill = _ok_rpc("projects.project_sessions", {"project_id": pid, "limit": 25})

        assert node["folders"] == []
        assert drill["project"]["folders"] == []
        assert [repo["path"] for repo in node["repos"]] == [str(outside)]
