"""Regression tests for DB-fingerprint validation in ``_sidebar_singleflight_cache``.

``GET /api/profiles/sessions/sidebar`` and ``GET /api/profiles/projects/tree`` sit
behind ``_sidebar_singleflight_cache`` (5s TTL). Unchanged stores must still hit the
cache and coalesce concurrent bursts, while any mutation to a target profile's
``state.db`` / ``-wal``, ``projects.db`` / ``-wal``, ``config.yaml``, corruption
latch, or served profile set must invalidate immediately without waiting for the TTL.
"""

from __future__ import annotations

import shutil
import sys
import threading
from pathlib import Path
from types import FunctionType

import pytest

from tests.waiting import wait_until


@pytest.fixture
def profiles_on_disk(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_cli import profiles
    from hermes_cli.web_routers import profiles as profiles_routes
    from hermes_constants import get_hermes_home

    default_home = get_hermes_home()
    profiles_root = default_home / "profiles"
    worker_home = profiles_root / "worker"

    for home in (default_home, worker_home):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    monkeypatch.setattr(profiles_routes, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
    profiles_routes._sidebar_profile_cache_clear()
    yield {"default": default_home, "worker": worker_home, "profiles_root": profiles_root}
    profiles_routes._sidebar_profile_cache_clear()


@pytest.fixture
def client(profiles_on_disk):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    http = TestClient(app)
    http.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return http


def _seed_session(home: Path, session_id: str, *, source: str = "desktop",
                  cwd: Path | None = None, parent_session_id: str | None = None,
                  title: str | None = None, model_config: dict | None = None) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as store:
        seed_session(
            store, session_id, source, cwd=str(cwd) if cwd else None,
            parent_session_id=parent_session_id, title=title, model_config=model_config,
        )
        seed_messages(store, session_id, {"role": "user", "content": "hi"})


def _rename_session(home: Path, session_id: str, title: str) -> None:
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.set_title(session_id, title)


def _seed_project(home: Path, name: str, folder: Path) -> str:
    from hermes_cli import projects_db

    with projects_db.connect_closing(db_path=home / "projects.db") as conn:
        return projects_db.create_project(conn, name=name, folders=[str(folder)])


def _rename_project(home: Path, project_id: str, new_name: str) -> None:
    from hermes_cli import projects_db

    with projects_db.connect_closing(db_path=home / "projects.db") as conn:
        projects_db.update_project(conn, project_id, name=new_name)


def _recent_ids(payload: dict) -> set[str]:
    return {row["id"] for row in payload["recents"]["sessions"]}


def _recent_titles(payload: dict) -> dict[str, str | None]:
    return {row["id"]: row.get("title") for row in payload["recents"]["sessions"]}


def test_pinned_oneshots_follow_store_fingerprint(client, profiles_on_disk, monkeypatch):
    """B2 changes to the pin bit invalidate the per-store sidebar fingerprint."""
    from persistence_assembly import open_persistence, profile_scope
    from persistence.sqlite.conversation import sessions as sqlite_sessions

    home = profiles_on_disk["default"]
    _seed_session(home, "O1", source="oneshot")
    _seed_session(profiles_on_disk["worker"], "W", source="oneshot")
    with open_persistence(profile_scope(home=profiles_on_disk["worker"])) as store:
        assert store.sessions.set_pinned("W", True)
    scans: list[str] = []
    real_list = sqlite_sessions.list_sessions_rich

    def count_scans(holder, *args, **kwargs):
        scans.append(str(Path(holder.db_path).resolve()))
        return real_list(holder, *args, **kwargs)

    monkeypatch.setattr(sqlite_sessions, "list_sessions_rich", count_scans)
    params = {
        "recents_profile": "default", "recents_limit": 1,
        "recents_exclude": "acp,cron,kanban,oneshot,subagent,tool,telegram",
        "messaging_exclude": "cli,local,desktop,acp,cron,kanban,oneshot,subagent,tool",
    }
    with open_persistence(profile_scope(home=home)) as store:
        assert store.sessions.set_pinned("O1", True)

    first = client.get("/api/profiles/sessions/sidebar", params=params)
    assert first.status_code == 200
    assert [row["id"] for row in first.json()["recents"]["pinned_oneshots"]] == ["O1"]
    assert all(row["source"] != "oneshot" for row in first.json()["messaging"]["sessions"])
    first_scans = len(scans)
    assert first_scans == 4
    validator = first.headers["etag"]
    cached = client.get("/api/profiles/sessions/sidebar", params=params,
                        headers={"If-None-Match": validator})
    assert cached.status_code == 304
    assert len(scans) == first_scans

    with open_persistence(profile_scope(home=home)) as store:
        assert store.sessions.set_pinned("O1", False)
    after = client.get("/api/profiles/sessions/sidebar", params=params,
                       headers={"If-None-Match": validator})
    assert after.status_code == 200
    assert after.headers["etag"] != validator
    assert after.json()["recents"]["pinned_oneshots"] == []
    assert len(scans) > first_scans
    worker_body = client.get("/api/profiles/sessions/sidebar",
                             params={**params, "recents_profile": "worker"}).json()
    assert [row["id"] for row in worker_body["recents"]["pinned_oneshots"]] == ["W"]
    assert all(path == str(home / "state.db") for path in scans[:first_scans])


def _wait_all_in_wrapper(worker_tids: set[int], wrapper: FunctionType) -> None:
    wrapper_code = wrapper.__code__

    def all_contenders_waiting() -> bool:
        frames = sys._current_frames()
        in_wrapped = 0
        for tid in worker_tids:
            frame = frames.get(tid)
            while frame is not None:
                if frame.f_code is wrapper_code:
                    in_wrapped += 1
                    break
                frame = frame.f_back
        return in_wrapped == len(worker_tids)

    wait_until(all_contenders_waiting, timeout=5, what="all contenders inside singleflight wrapper")


def test_sidebar_sessions_invalidates_immediately_on_branch_and_rename(
    client, profiles_on_disk, monkeypatch
):
    from hermes_cli.web_routers import profiles as profiles_routes

    default_home = profiles_on_disk["default"]
    _seed_session(default_home, "parent-1", title="parent")

    reads = 0
    scope_calls = 0
    real_read = profiles_routes._read_profile_db
    real_scope = profiles_routes.subagent_listing_scope

    def counting_read(*args, **kwargs):
        nonlocal reads
        reads += 1
        return real_read(*args, **kwargs)

    def counting_scope(*args, **kwargs):
        nonlocal scope_calls
        scope_calls += 1
        return real_scope(*args, **kwargs)

    monkeypatch.setattr(profiles_routes, "_read_profile_db", counting_read)
    monkeypatch.setattr(profiles_routes, "subagent_listing_scope", counting_scope)

    params = {"recents_profile": "all", "recents_limit": 21}
    first = client.get("/api/profiles/sessions/sidebar", params=params).json()
    assert _recent_ids(first) == {"parent-1"}
    reads_after_first = reads
    scope_calls_after_first = scope_calls
    assert reads_after_first == 1
    assert scope_calls_after_first == 1

    cached = client.get("/api/profiles/sessions/sidebar", params=params).json()
    assert _recent_ids(cached) == {"parent-1"}
    assert reads == reads_after_first
    assert scope_calls == scope_calls_after_first

    _seed_session(
        default_home, "branch-1", parent_session_id="parent-1", title="branch",
        model_config={"_branched_from": "parent-1"},
    )
    after_branch = client.get("/api/profiles/sessions/sidebar", params=params).json()
    assert _recent_ids(after_branch) == {"parent-1", "branch-1"}
    assert reads > reads_after_first
    assert scope_calls > scope_calls_after_first

    _rename_session(default_home, "branch-1", "branch-renamed")
    after_rename = client.get("/api/profiles/sessions/sidebar", params=params).json()
    assert _recent_titles(after_rename)["branch-1"] == "branch-renamed"


def test_sidebar_sessions_invalidates_with_live_open_writer(
    client, profiles_on_disk, monkeypatch
):
    from hermes_cli.web_routers import profiles as profiles_routes
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    default_home = profiles_on_disk["default"]
    reads = 0
    scope_calls = 0
    real_read = profiles_routes._read_profile_db
    real_scope = profiles_routes.subagent_listing_scope

    def counting_read(*args, **kwargs):
        nonlocal reads
        reads += 1
        return real_read(*args, **kwargs)

    def counting_scope(*args, **kwargs):
        nonlocal scope_calls
        scope_calls += 1
        return real_scope(*args, **kwargs)

    monkeypatch.setattr(profiles_routes, "_read_profile_db", counting_read)
    monkeypatch.setattr(profiles_routes, "subagent_listing_scope", counting_scope)

    params = {"recents_profile": "default", "recents_limit": 26}
    with open_persistence(profile_scope(home=default_home)) as store:
        seed_session(store, "live-parent", "desktop", title="parent")
        seed_messages(store, "live-parent", {"role": "user", "content": "hi"})

        first = client.get("/api/profiles/sessions/sidebar", params=params).json()
        assert _recent_ids(first) == {"live-parent"}
        assert reads == 1
        assert scope_calls == 1

        cached = client.get("/api/profiles/sessions/sidebar", params=params).json()
        assert _recent_ids(cached) == {"live-parent"}
        assert reads == 1
        assert scope_calls == 1

        seed_session(
            store, "live-branch", "desktop", parent_session_id="live-parent",
            title="branch", model_config={"_branched_from": "live-parent"},
        )
        seed_messages(store, "live-branch", {"role": "user", "content": "branch turn"})

        after_branch = client.get("/api/profiles/sessions/sidebar", params=params).json()
        assert _recent_ids(after_branch) == {"live-parent", "live-branch"}
        assert reads == 2
        assert scope_calls == 2


def test_sidebar_sessions_respects_profile_scope_roster_and_config_changes(
    client, profiles_on_disk, monkeypatch
):
    from hermes_cli.web_routers import profiles as profiles_routes

    default_home = profiles_on_disk["default"]
    worker_home = profiles_on_disk["worker"]
    profiles_root = profiles_on_disk["profiles_root"]

    _seed_session(default_home, "default-1")
    _seed_session(worker_home, "worker-1")

    reads: list[str] = []
    scope_homes: list[str] = []
    real_read = profiles_routes._read_profile_db
    real_scope = profiles_routes.subagent_listing_scope

    def recording_read(name, home, errors, fn):
        reads.append(name)
        return real_read(name, home, errors, fn)

    def recording_scope(home, *args, **kwargs):
        scope_homes.append(str(home))
        return real_scope(home, *args, **kwargs)

    monkeypatch.setattr(profiles_routes, "_read_profile_db", recording_read)
    monkeypatch.setattr(profiles_routes, "subagent_listing_scope", recording_scope)

    all_params = {"recents_profile": "all", "recents_limit": 22}
    worker_params = {"recents_profile": "worker", "recents_limit": 22}

    assert _recent_ids(client.get("/api/profiles/sessions/sidebar", params=all_params).json()) == {
        "default-1", "worker-1"
    }
    assert _recent_ids(client.get("/api/profiles/sessions/sidebar", params=worker_params).json()) == {
        "worker-1"
    }
    reads.clear()
    scope_homes.clear()

    _seed_session(default_home, "default-2")
    worker_cached = client.get("/api/profiles/sessions/sidebar", params=worker_params).json()
    assert _recent_ids(worker_cached) == {"worker-1"}
    assert reads == []
    assert scope_homes == []

    all_after_default = client.get("/api/profiles/sessions/sidebar", params=all_params).json()
    assert _recent_ids(all_after_default) == {"default-1", "default-2", "worker-1"}
    assert reads == ["default"]
    reads.clear()

    _seed_session(worker_home, "worker-2")
    worker_fresh = client.get("/api/profiles/sessions/sidebar", params=worker_params).json()
    assert _recent_ids(worker_fresh) == {"worker-1", "worker-2"}
    assert reads == ["worker"]
    reads.clear()

    beta_home = profiles_root / "beta"
    beta_home.mkdir()
    (beta_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    _seed_session(beta_home, "beta-1")
    all_after_add = client.get("/api/profiles/sessions/sidebar", params=all_params).json()
    assert _recent_ids(all_after_add) == {"default-1", "default-2", "worker-1", "worker-2", "beta-1"}

    shutil.rmtree(beta_home)
    all_after_delete = client.get("/api/profiles/sessions/sidebar", params=all_params).json()
    assert _recent_ids(all_after_delete) == {"default-1", "default-2", "worker-1", "worker-2"}

    _seed_session(
        worker_home, "worker-sub", source="subagent", parent_session_id="worker-1",
        model_config={"_delegate_from": "worker-1"},
    )
    sub_params = {
        "recents_profile": "worker",
        "recents_limit": 22,
        "recents_exclude": "cron,subagent",
    }
    before_toggle = client.get("/api/profiles/sessions/sidebar", params=sub_params).json()
    assert "worker-sub" not in _recent_ids(before_toggle)

    (worker_home / "config.yaml").write_text("sessions:\n  show_subagents: true\n", encoding="utf-8")
    after_toggle = client.get("/api/profiles/sessions/sidebar", params=sub_params).json()
    assert "worker-sub" in _recent_ids(after_toggle)


def test_sidebar_sessions_invalidates_on_managed_config_toggle(
    client, profiles_on_disk, tmp_path, monkeypatch
):
    from hermes_cli import managed_scope

    worker_home = profiles_on_disk["worker"]
    managed_dir = tmp_path / "managed"
    managed_dir.mkdir()
    managed_cfg = managed_dir / "config.yaml"
    managed_cfg.write_text("sessions:\n  show_subagents: false\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed_dir))
    managed_scope.invalidate_managed_cache()

    _seed_session(worker_home, "worker-managed-parent")
    _seed_session(
        worker_home, "worker-managed-sub", source="subagent",
        parent_session_id="worker-managed-parent",
        model_config={"_delegate_from": "worker-managed-parent"},
    )

    params = {
        "recents_profile": "worker",
        "recents_limit": 27,
        "recents_exclude": "cron,subagent",
    }
    try:
        before = client.get("/api/profiles/sessions/sidebar", params=params).json()
        assert "worker-managed-sub" not in _recent_ids(before)

        managed_cfg.write_text("sessions:\n  show_subagents: true\n", encoding="utf-8")
        after = client.get("/api/profiles/sessions/sidebar", params=params).json()
        assert "worker-managed-sub" in _recent_ids(after)
    finally:
        managed_scope.invalidate_managed_cache()


def test_sidebar_sessions_invalidates_when_storage_corrupt_latch_flips(client, profiles_on_disk):
    from persistence.sqlite._state.health import mark_storage_corrupt, reset_storage_state

    default_home = profiles_on_disk["default"]
    _seed_session(default_home, "healthy-1")
    db_path = default_home / "state.db"
    params = {"recents_profile": "default", "recents_limit": 23}

    try:
        healthy = client.get("/api/profiles/sessions/sidebar", params=params).json()
        assert healthy["storage"] == {}
        assert _recent_ids(healthy) == {"healthy-1"}

        mark_storage_corrupt(db_path, RuntimeError("database disk image is malformed"))
        latched = client.get("/api/profiles/sessions/sidebar", params=params).json()
        assert latched["storage"] == {"default": "corrupt"}
    finally:
        reset_storage_state(db_path)


def test_projects_tree_invalidates_immediately_on_projects_and_state_mutations(
    client, profiles_on_disk, tmp_path, monkeypatch
):
    from hermes_cli.web_routers import profiles as profiles_routes

    default_home = profiles_on_disk["default"]
    worker_home = profiles_on_disk["worker"]
    repo_dir = tmp_path / "repos" / "alpha"
    worker_repo_dir = tmp_path / "repos" / "worker-repo"
    repo_dir.mkdir(parents=True)
    worker_repo_dir.mkdir(parents=True)

    _seed_session(default_home, "default-p1", cwd=repo_dir)
    _seed_session(worker_home, "worker-p1", cwd=worker_repo_dir)
    alpha_id = _seed_project(default_home, "Alpha", repo_dir)
    worker_proj_id = _seed_project(worker_home, "WorkerProj", worker_repo_dir)

    reads: list[str] = []
    real_read = profiles_routes._read_profile_db

    def recording_read(name, home, errors, fn):
        reads.append(name)
        return real_read(name, home, errors, fn)

    monkeypatch.setattr(profiles_routes, "_read_profile_db", recording_read)

    all_params = {"preview_limit": 3, "session_limit": 2001}
    worker_params = {"preview_limit": 3, "session_limit": 2001, "profile": "worker"}

    def _declared_by_label(payload: dict) -> dict[str, dict]:
        return {p["label"]: p for p in payload["projects"] if not p.get("isNoProject")}

    first = client.get("/api/profiles/projects/tree", params=all_params).json()
    assert _declared_by_label(first)["Alpha"]["sessionCount"] == 1
    assert "WorkerProj" in _declared_by_label(client.get("/api/profiles/projects/tree", params=worker_params).json())
    reads.clear()

    client.get("/api/profiles/projects/tree", params=all_params).json()
    client.get("/api/profiles/projects/tree", params=worker_params).json()
    assert reads == []

    _rename_project(default_home, alpha_id, "Alpha Renamed")
    client.get("/api/profiles/projects/tree", params=worker_params).json()
    assert reads == []

    after_proj_rename = client.get("/api/profiles/projects/tree", params=all_params).json()
    assert "Alpha Renamed" in _declared_by_label(after_proj_rename)
    reads.clear()

    _seed_session(default_home, "default-p2", cwd=repo_dir)
    after_session_add = client.get("/api/profiles/projects/tree", params=all_params).json()
    assert _declared_by_label(after_session_add)["Alpha Renamed"]["sessionCount"] == 2

    _rename_project(worker_home, worker_proj_id, "WorkerProj Renamed")
    after_worker_rename = client.get("/api/profiles/projects/tree", params=worker_params).json()
    assert "WorkerProj Renamed" in _declared_by_label(after_worker_rename)


def test_sidebar_singleflight_coalesces_concurrent_requests_and_catches_mid_flight_writes(
    profiles_on_disk, monkeypatch
):
    from hermes_cli.web_routers import profiles as profiles_routes

    default_home = profiles_on_disk["default"]
    _seed_session(default_home, "parent-concurrent")

    workers = 8
    entered = threading.Event()
    release = threading.Event()
    scans = 0
    scans_lock = threading.Lock()
    real_read = profiles_routes._read_profile_db

    def gated_read(name, home, errors, fn):
        nonlocal scans
        with scans_lock:
            scans += 1
        result = real_read(name, home, errors, fn)
        entered.set()
        assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(profiles_routes, "_read_profile_db", gated_read)

    results: list[dict | None] = [None] * workers
    errors: list[BaseException] = []

    def run_worker(idx: int) -> None:
        try:
            results[idx] = profiles_routes.get_profiles_sessions_sidebar(
                recents_profile="default", recents_limit=24
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=run_worker, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()

    assert entered.wait(timeout=5)
    _wait_all_in_wrapper(
        {t.ident for t in threads if t.ident is not None},
        profiles_routes.get_profiles_sessions_sidebar,
    )
    release.set()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    assert errors == []
    assert scans == 1
    assert len({id(r) for r in results}) == workers
    assert all(_recent_ids(r) == {"parent-concurrent"} for r in results if r is not None)

    entered.clear()
    release.clear()
    _seed_session(default_home, "parent-inflight")

    inflight_out: list[dict] = []

    def run_inflight() -> None:
        inflight_out.append(
            profiles_routes.get_profiles_sessions_sidebar(
                recents_profile="default", recents_limit=25
            )
        )

    holder = threading.Thread(target=run_inflight)
    holder.start()
    assert entered.wait(timeout=5)

    _seed_session(default_home, "midflight-branch")
    release.set()
    holder.join(timeout=5)
    assert not holder.is_alive()
    assert _recent_ids(inflight_out[0]) == {"parent-concurrent", "parent-inflight"}

    monkeypatch.setattr(profiles_routes, "_read_profile_db", real_read)
    after = profiles_routes.get_profiles_sessions_sidebar(
        recents_profile="default", recents_limit=25
    )
    assert _recent_ids(after) == {"parent-concurrent", "parent-inflight", "midflight-branch"}


def test_projects_tree_coalesces_concurrent_requests_and_returns_copies(
    profiles_on_disk, tmp_path, monkeypatch
):
    from hermes_cli.web_routers import profiles as profiles_routes

    default_home = profiles_on_disk["default"]
    repo_dir = tmp_path / "repos" / "concurrent"
    repo_dir.mkdir(parents=True)
    _seed_session(default_home, "tree-concurrent", cwd=repo_dir)
    _seed_project(default_home, "Concurrent", repo_dir)

    workers = 8
    entered = threading.Event()
    release = threading.Event()
    scans = 0
    scans_lock = threading.Lock()
    real_read = profiles_routes._read_profile_db

    def gated_read(name, home, errors, fn):
        nonlocal scans
        with scans_lock:
            scans += 1
        result = real_read(name, home, errors, fn)
        entered.set()
        assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(profiles_routes, "_read_profile_db", gated_read)

    results: list[dict | None] = [None] * workers
    errors: list[BaseException] = []

    def run_worker(idx: int) -> None:
        try:
            results[idx] = profiles_routes.get_profiles_projects_tree(
                preview_limit=3, session_limit=2002, profile="default"
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=run_worker, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()

    assert entered.wait(timeout=5)
    _wait_all_in_wrapper(
        {t.ident for t in threads if t.ident is not None},
        profiles_routes.get_profiles_projects_tree,
    )
    release.set()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    assert errors == []
    assert scans == 1
    assert len({id(r) for r in results}) == workers
    assert all(r == results[0] for r in results)
