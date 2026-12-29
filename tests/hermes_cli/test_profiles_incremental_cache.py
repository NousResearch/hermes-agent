"""Per-profile incremental caching, per-key singleflight, and pre-encoded 304 for profile lists."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest
from starlette.testclient import TestClient


@pytest.fixture
def env(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_cli import profiles
    from hermes_cli.web_routers import profiles as profiles_routes
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    default_home = get_hermes_home()
    profiles_root = default_home / "profiles"
    worker_home = profiles_root / "worker"
    gamma_home = profiles_root / "gamma"
    for home in (default_home, worker_home, gamma_home):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    monkeypatch.setattr(profiles_routes, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
    profiles_routes._sidebar_profile_cache_clear()

    http = TestClient(app)
    http.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    yield {
        "client": http,
        "default": default_home,
        "worker": worker_home,
        "gamma": gamma_home,
        "profiles_root": profiles_root,
        "tmp": tmp_path,
    }
    profiles_routes._sidebar_profile_cache_clear()


def _seed(home: Path, sid: str, *, title: str | None = None, cwd: Path | None = None,
          source: str = "desktop", parent_session_id: str | None = None,
          model_config: dict | None = None) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, sid, source, cwd=str(cwd) if cwd else None,
                     parent_session_id=parent_session_id, title=title, model_config=model_config)
        seed_messages(store, sid, {"role": "user", "content": f"hello {sid}"})


def _seed_project(home: Path, name: str, folder: Path) -> str:
    from hermes_cli import projects_db
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    folder.mkdir(parents=True, exist_ok=True)
    tok = set_hermes_home_override(home)
    try:
        with projects_db.connect_closing() as conn:
            return projects_db.create_project(conn, name=name, folders=[str(folder)])
    finally:
        reset_hermes_home_override(tok)


def _session_ids(payload: dict) -> set[str]:
    return {r["id"] for r in payload["sessions"]}


def _tree_session_counts(payload: dict) -> dict[str, int]:
    return {p["label"]: p["sessionCount"] for p in payload["projects"] if not p.get("isNoProject")}


def _tree_preview_titles(payload: dict) -> dict[str, str | None]:
    out = {}
    for p in payload["projects"]:
        for s in p.get("previewSessions") or []:
            out[s["id"]] = s.get("title")
    return out


def _record_reads(monkeypatch) -> list[str]:
    from hermes_cli.web_routers import profiles as profiles_routes

    reads: list[str] = []
    real_read = profiles_routes._read_profile_db

    def _rec(name, home, errors, fn):
        reads.append(name)
        return real_read(name, home, errors, fn)

    monkeypatch.setattr(profiles_routes, "_read_profile_db", _rec)
    return reads


def test_http_retries_failed_scan(env, monkeypatch):
    from hermes_cli.web_routers import profiles

    _seed(env["default"], "retry-chat")
    url = "/api/profiles/sessions?profile=default"
    env["client"].get(url + "&limit=1")

    def fail(name, home, errors, fn):
        errors.append({"profile": name, "error": "temporary"})

    with monkeypatch.context() as ctx:
        ctx.setattr(profiles, "_read_profile_db", fail)
        assert env["client"].get(url).json()["errors"]
    assert _session_ids(env["client"].get(url).json()) == {"retry-chat"}


def test_projects_tree_rebuilds_only_changed_profile(env, monkeypatch):
    repo_d = env["tmp"] / "rd"
    repo_w = env["tmp"] / "rw"
    repo_g = env["tmp"] / "rg"
    for r in (repo_d, repo_w, repo_g):
        r.mkdir()
    _seed(env["default"], "d1", cwd=repo_d)
    _seed(env["worker"], "w1", cwd=repo_w)
    _seed(env["gamma"], "g1", cwd=repo_g)
    _seed_project(env["default"], "ProjD", repo_d)
    _seed_project(env["worker"], "ProjW", repo_w)
    _seed_project(env["gamma"], "ProjG", repo_g)

    reads = _record_reads(monkeypatch)
    r1 = env["client"].get("/api/profiles/projects/tree")
    assert r1.status_code == 200
    assert _tree_session_counts(r1.json()) == {"ProjD": 1, "ProjW": 1, "ProjG": 1}
    reads.clear()

    _seed(env["default"], "d2", cwd=repo_d)
    r2 = env["client"].get("/api/profiles/projects/tree")
    assert r2.status_code == 200
    assert _tree_session_counts(r2.json()) == {"ProjD": 2, "ProjW": 1, "ProjG": 1}
    assert reads == ["default"], f"expected only default rebuilt, got {reads}"


def test_profiles_sessions_all_rebuilds_only_changed_profile_and_hits_cache(env, monkeypatch):
    _seed(env["default"], "d1")
    _seed(env["worker"], "w1")
    _seed(env["gamma"], "g1")

    reads = _record_reads(monkeypatch)
    r1 = env["client"].get("/api/profiles/sessions?profile=all&limit=50")
    assert r1.status_code == 200
    assert _session_ids(r1.json()) == {"d1", "w1", "g1"}
    reads.clear()

    r_hit = env["client"].get("/api/profiles/sessions?profile=all&limit=50")
    assert r_hit.status_code == 200
    assert reads == [], f"expected full cache hit with 0 DB reads, got {reads}"

    _seed(env["default"], "d2")
    r2 = env["client"].get("/api/profiles/sessions?profile=all&limit=50")
    assert r2.status_code == 200
    assert _session_ids(r2.json()) == {"d1", "d2", "w1", "g1"}
    assert reads == ["default"], f"expected only default rebuilt, got {reads}"


@pytest.mark.parametrize("url", [
    "/api/profiles/projects/tree",
    "/api/profiles/sessions?profile=all&limit=50",
    "/api/profiles/sessions/sidebar?recents_limit=50",
])
def test_304_answers_without_rebuilding_body_or_reencoding(env, monkeypatch, url):
    from hermes_cli.web_routers import sessions as sessions_mod

    repo = env["tmp"] / "repo-304"
    repo.mkdir()
    for i in range(6):
        _seed(env["default"], f"d{i}", title=f"long-title-{i}-" + "x" * 60, cwd=repo)
    _seed_project(env["default"], "P304", repo)
    reads = _record_reads(monkeypatch)

    dumps_calls = 0
    real_dumps = sessions_mod.json.dumps

    def _counting_dumps(*args, **kwargs):
        nonlocal dumps_calls
        dumps_calls += 1
        return real_dumps(*args, **kwargs)

    monkeypatch.setattr(sessions_mod.json, "dumps", _counting_dumps)

    # First request (gzip)
    r_gz = env["client"].get(url, headers={"Accept-Encoding": "gzip"})
    assert r_gz.status_code == 200
    etag_gz = r_gz.headers["etag"]
    assert etag_gz.endswith('-gzip"')

    reads.clear()
    dumps_calls = 0

    # Matching gzip 304 must skip DB reads AND json.dumps.
    r_304 = env["client"].get(url, headers={"Accept-Encoding": "gzip", "If-None-Match": etag_gz})
    assert r_304.status_code == 304
    assert r_304.content == b""
    assert reads == []
    assert dumps_calls == 0, f"{url} re-encoded JSON on cached 304 ({dumps_calls} calls)"

    # Identity client shares the same cached bytes/digest without re-encoding and gets identity ETag.
    r_id = env["client"].get(url, headers={"Accept-Encoding": "identity", "If-None-Match": etag_gz})
    assert r_id.status_code == 200
    etag_id = r_id.headers["etag"]
    assert not etag_id.endswith('-gzip"')
    assert dumps_calls == 0
    r_id_304 = env["client"].get(url, headers={"Accept-Encoding": "identity", "If-None-Match": etag_id})
    assert r_id_304.status_code == 304
    assert dumps_calls == 0


def test_singleflight_shares_one_rebuild_and_distinct_keys_run_concurrently(env, monkeypatch):
    from hermes_cli.web_routers import profiles as profiles_routes

    _seed(env["default"], "d1")
    _seed(env["worker"], "w1")

    # 1. Distinct keys must NOT block behind a single global lock (test on projects/tree too).
    barrier = threading.Barrier(2, timeout=3.0)
    real_read = profiles_routes._read_profile_db

    def _barrier_read(name, home, errors, fn):
        barrier.wait()
        return real_read(name, home, errors, fn)

    monkeypatch.setattr(profiles_routes, "_read_profile_db", _barrier_read)
    errs: list[BaseException] = []

    def _fetch(profile: str):
        try:
            r = env["client"].get(f"/api/profiles/projects/tree?profile={profile}")
            assert r.status_code == 200
        except BaseException as exc:
            errs.append(exc)

    t1 = threading.Thread(target=_fetch, args=("default",))
    t2 = threading.Thread(target=_fetch, args=("worker",))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert errs == [], f"distinct profile keys serialized or failed: {errs}"

    # 2. Identical concurrent keys coalesce into one rebuild.
    monkeypatch.setattr(profiles_routes, "_read_profile_db", real_read)
    profiles_routes._sidebar_profile_cache_clear()
    _seed(env["default"], "d2")  # bust outer cache
    entered = threading.Event()
    release = threading.Event()
    calls = 0
    lock = threading.Lock()

    def _gated_read(name, home, errors, fn):
        nonlocal calls
        with lock:
            calls += 1
        res = real_read(name, home, errors, fn)
        entered.set()
        assert release.wait(timeout=5)
        return res

    monkeypatch.setattr(profiles_routes, "_read_profile_db", _gated_read)
    threads = [threading.Thread(target=lambda: env["client"].get("/api/profiles/sessions?profile=default&limit=33"))
               for _ in range(4)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=5)
    release.set()
    for t in threads:
        t.join(timeout=5)
    assert calls == 1


def test_freshness_changed_title(env):
    from persistence_assembly import open_persistence, profile_scope

    repo = env["tmp"] / "repo-title"
    repo.mkdir()
    _seed(env["default"], "t1", title="Before", cwd=repo)
    assert env["client"].get("/api/profiles/sessions?profile=all").json()["sessions"][0]["title"] == "Before"
    assert _tree_preview_titles(env["client"].get("/api/profiles/projects/tree").json())["t1"] == "Before"

    with open_persistence(profile_scope(home=env["default"])) as store:
        store.sessions.set_title("t1", "After")

    assert env["client"].get("/api/profiles/sessions?profile=all").json()["sessions"][0]["title"] == "After"
    assert _tree_preview_titles(env["client"].get("/api/profiles/projects/tree").json())["t1"] == "After"


def test_freshness_new_chat(env):
    repo = env["tmp"] / "repo-new"
    repo.mkdir()
    _seed_project(env["default"], "PNew", repo)
    _seed(env["default"], "n1", cwd=repo)
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json()) == {"n1"}
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())["PNew"] == 1

    _seed(env["default"], "n2", cwd=repo)
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json()) == {"n1", "n2"}
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())["PNew"] == 2


def test_freshness_pinning_an_aged_chat(env):
    """A pin is a store write like any other: the cached tree must not outlive it."""
    from persistence_assembly import open_persistence, profile_scope

    repo = env["tmp"] / "repo-pin"
    repo.mkdir()
    _seed_project(env["default"], "PPin", repo)
    _seed(env["default"], "aged", cwd=repo)
    _seed(env["default"], "newest", cwd=repo)
    url = "/api/profiles/projects/tree?session_limit=1"
    assert _tree_session_counts(env["client"].get(url).json())["PPin"] == 1

    for pinned, count in ((True, 2), (False, 1)):
        with open_persistence(profile_scope(home=env["default"])) as store:
            store.sessions.set_pinned("aged", pinned)
        assert _tree_session_counts(env["client"].get(url).json())["PPin"] == count


def test_freshness_deleted_chat(env):
    from persistence_assembly import open_persistence, profile_scope

    repo = env["tmp"] / "repo-del"
    repo.mkdir()
    _seed_project(env["default"], "PDel", repo)
    _seed(env["default"], "del1", cwd=repo)
    _seed(env["default"], "del2", cwd=repo)
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json()) == {"del1", "del2"}
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())["PDel"] == 2

    with open_persistence(profile_scope(home=env["default"])) as store:
        store.sessions.delete("del1", media_root=env["default"] / "image_cache")

    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json()) == {"del2"}
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())["PDel"] == 1


def test_freshness_archived_chat(env):
    from persistence_assembly import open_persistence, profile_scope

    repo = env["tmp"] / "repo-arch"
    repo.mkdir()
    _seed_project(env["default"], "PArch", repo)
    _seed(env["default"], "a1", cwd=repo)
    _seed(env["default"], "a2", cwd=repo)
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all&archived=exclude").json()) == {"a1", "a2"}
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all&archived=only").json()) == set()
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())["PArch"] == 2

    with open_persistence(profile_scope(home=env["default"])) as store:
        store.sessions.set_archived("a1", True)

    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all&archived=exclude").json()) == {"a2"}
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all&archived=only").json()) == {"a1"}
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())["PArch"] == 1


def test_freshness_moved_chat(env):
    from persistence_assembly import open_persistence, profile_scope

    repo_a = env["tmp"] / "repo-a"
    repo_b = env["tmp"] / "repo-b"
    repo_a.mkdir()
    repo_b.mkdir()
    _seed_project(env["default"], "PA", repo_a)
    _seed_project(env["default"], "PB", repo_b)
    _seed(env["default"], "m1", cwd=repo_a)
    _seed(env["default"], "m2", cwd=repo_b)

    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json()) == {"PA": 1, "PB": 1}
    rows1 = {r["id"]: r["cwd"] for r in env["client"].get("/api/profiles/sessions?profile=all").json()["sessions"]}
    assert rows1["m1"] == str(repo_a)

    with open_persistence(profile_scope(home=env["default"])) as store:
        store.sessions.update_cwd("m1", str(repo_b))

    counts = _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())
    assert counts.get("PB") == 2 and counts.get("PA", 0) == 0
    rows2 = {r["id"]: r["cwd"] for r in env["client"].get("/api/profiles/sessions?profile=all").json()["sessions"]}
    assert rows2["m1"] == str(repo_b)


def test_freshness_new_project(env):
    repo = env["tmp"] / "repo-proj"
    repo.mkdir()
    _seed(env["default"], "p1", cwd=repo)
    assert "BrandNew" not in _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json())

    _seed_project(env["default"], "BrandNew", repo)
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json()).get("BrandNew") == 1


def test_freshness_changed_profile(env, monkeypatch):
    _seed(env["default"], "d1")
    _seed(env["worker"], "w1")
    _seed(env["worker"], "w-sub", source="subagent", parent_session_id="w1",
          model_config={"_delegate_from": "w1"})
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json()) == {"d1", "w1"}

    # Enable show_subagents in worker config.yaml.
    (env["worker"] / "config.yaml").write_text("sessions:\n  show_subagents: true\n", encoding="utf-8")
    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json()) == {"d1", "w1", "w-sub"}

    # Edit profile.yaml (must invalidate cached fingerprint even if DB is untouched;
    # default's cached entry stays hot, while gamma has no state.db to cache).
    reads = _record_reads(monkeypatch)
    (env["worker"] / "profile.yaml").write_text("display_name: Worker Renamed\n", encoding="utf-8")
    assert env["client"].get("/api/profiles/sessions?profile=all").status_code == 200
    assert "worker" in reads and "default" not in reads
    delta = env["profiles_root"] / "delta"
    delta.mkdir()
    (delta / "config.yaml").write_text("{}\n", encoding="utf-8")
    _seed(delta, "delta-1")
    assert "delta-1" in _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json())
    assert "delta-1" in _tree_preview_titles(env["client"].get("/api/profiles/projects/tree").json())

    # Remove delta.
    shutil.rmtree(delta)
    assert "delta-1" not in _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json())
    assert "delta-1" not in _tree_preview_titles(env["client"].get("/api/profiles/projects/tree").json())


def test_freshness_two_profiles_written_simultaneously(env, monkeypatch):
    repo_d = env["tmp"] / "sim-d"
    repo_w = env["tmp"] / "sim-w"
    repo_g = env["tmp"] / "sim-g"
    for r in (repo_d, repo_w, repo_g):
        r.mkdir()
    _seed(env["default"], "d1", cwd=repo_d)
    _seed(env["worker"], "w1", cwd=repo_w)
    _seed(env["gamma"], "g1", cwd=repo_g)
    _seed_project(env["default"], "SimD", repo_d)
    _seed_project(env["worker"], "SimW", repo_w)
    _seed_project(env["gamma"], "SimG", repo_g)

    assert _session_ids(env["client"].get("/api/profiles/sessions?profile=all").json()) == {"d1", "w1", "g1"}
    assert _tree_session_counts(env["client"].get("/api/profiles/projects/tree").json()) == {
        "SimD": 1, "SimW": 1, "SimG": 1
    }

    reads = _record_reads(monkeypatch)
    gate = threading.Barrier(2, timeout=3.0)

    def _write(home: Path, sid: str, cwd: Path):
        gate.wait()
        _seed(home, sid, cwd=cwd)

    t1 = threading.Thread(target=_write, args=(env["default"], "d2", repo_d))
    t2 = threading.Thread(target=_write, args=(env["worker"], "w2", repo_w))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    sess = env["client"].get("/api/profiles/sessions?profile=all").json()
    assert _session_ids(sess) == {"d1", "d2", "w1", "w2", "g1"}
    assert set(reads) == {"default", "worker"}, f"sessions re-read unexpected profiles: {reads}"
    reads.clear()

    tree = env["client"].get("/api/profiles/projects/tree").json()
    assert _tree_session_counts(tree) == {"SimD": 2, "SimW": 2, "SimG": 1}
    assert set(reads) == {"default", "worker"}, f"tree re-read unexpected profiles: {reads}"


def test_projects_tree_expires_deleted_workspace_after_ttl(env, monkeypatch):
    from hermes_cli.web_routers import profiles as profiles_routes

    now = [1000.0]
    monkeypatch.setattr(profiles_routes.time, "monotonic", lambda: now[0])

    repo = env["tmp"] / "garden"
    (repo / ".git").mkdir(parents=True)
    _seed(env["default"], "g-chat", cwd=repo)

    # Prime once so projects.db exists on disk before measuring the cached slice fingerprint.
    env["client"].get("/api/profiles/projects/tree?profile=default")
    now[0] += 10.0
    r1 = env["client"].get("/api/profiles/projects/tree?profile=default")
    assert r1.status_code == 200
    assert "garden" in {p["label"] for p in r1.json()["projects"]}
    etag1 = r1.headers["etag"]

    # Delete the workspace directory without modifying state.db or config.yaml.
    shutil.rmtree(repo)
    now[0] += 10.0

    r2 = env["client"].get("/api/profiles/projects/tree?profile=default", headers={"If-None-Match": etag1})
    assert r2.status_code == 200
    labels = {p["label"] for p in r2.json()["projects"]}
    assert "garden" not in labels
    assert r2.headers["etag"] != etag1


def test_projects_tree_all_profiles_caps_expiry_at_earliest_reused_slice(env, monkeypatch):
    """Warm single profile at 0 s, delete dir, fetch all profiles at 4 s -> expires before 6 s."""
    from hermes_cli.web_routers import profiles as profiles_routes

    now = [1500.0]
    monkeypatch.setattr(profiles_routes.time, "monotonic", lambda: now[0])

    repo = env["tmp"] / "staggered"
    (repo / ".git").mkdir(parents=True)
    _seed(env["default"], "s-chat", cwd=repo)

    # Prime projects.db on disk, then reset clock to 0 s for the staggered sequence.
    env["client"].get("/api/profiles/projects/tree?profile=default")
    now[0] = 1600.0
    r0 = env["client"].get("/api/profiles/projects/tree?profile=default")
    assert r0.status_code == 200
    assert "staggered" in {p["label"] for p in r0.json()["projects"]}

    shutil.rmtree(repo)
    now[0] = 1604.0  # slice cached at 0 s (expires at 5 s) is reused inside the all-profiles response
    r4 = env["client"].get("/api/profiles/projects/tree")
    assert r4.status_code == 200
    etag4 = r4.headers["etag"]
    assert "staggered" in {p["label"] for p in r4.json()["projects"]}

    now[0] = 1606.0  # past the 5 s slice expiry; aggregate entry must not serve stale 304/200
    r6 = env["client"].get("/api/profiles/projects/tree", headers={"If-None-Match": etag4})
    assert r6.status_code == 200
    assert "staggered" not in {p["label"] for p in r6.json()["projects"]}
    assert r6.headers["etag"] != etag4


def test_profiles_sessions_picks_up_show_subagents_env_change_after_ttl(env, monkeypatch):
    from hermes_cli.web_routers import profiles as profiles_routes

    now = [2000.0]
    monkeypatch.setattr(profiles_routes.time, "monotonic", lambda: now[0])
    (env["default"] / "config.yaml").write_text("sessions:\n  show_subagents: ${TEST_SHOW_SUBAGENTS_FLAG}\n",
                                                encoding="utf-8")
    _seed(env["default"], "parent-1")
    _seed(env["default"], "sub-1", source="subagent", parent_session_id="parent-1",
          model_config={"_delegate_from": "parent-1"})

    monkeypatch.setenv("TEST_SHOW_SUBAGENTS_FLAG", "false")
    r1 = env["client"].get("/api/profiles/sessions?profile=default&limit=50")
    assert r1.status_code == 200
    assert _session_ids(r1.json()) == {"parent-1"}
    etag1 = r1.headers["etag"]

    monkeypatch.setenv("TEST_SHOW_SUBAGENTS_FLAG", "true")
    now[0] += 10.0
    r2 = env["client"].get("/api/profiles/sessions?profile=default&limit=50", headers={"If-None-Match": etag1})
    assert r2.status_code == 200
    assert _session_ids(r2.json()) == {"parent-1", "sub-1"}


def test_profiles_sessions_exclude_pinned_tracks_owner_rule_change(env, monkeypatch):
    from hermes_cli.web_routers import profiles as profiles_routes
    from persistence.authority.vocabulary import OwnerRule
    from persistence_assembly import open_persistence, profile_scope

    now = [3000.0]
    monkeypatch.setattr(profiles_routes.time, "monotonic", lambda: now[0])
    _seed(env["default"], "root-pin")
    _seed(env["default"], "tip-1")
    with open_persistence(profile_scope(home=env["default"])) as store:
        store.sessions.set_pinned("root-pin", True)

    base_rule = OwnerRule(host_subject="host", login_providers=frozenset({"local"}), messaging_labels=frozenset())
    updated_rule = OwnerRule(host_subject="host", login_providers=frozenset({"local", "plugin-sso"}),
                             messaging_labels=frozenset())
    rule_box = [base_rule]
    monkeypatch.setattr(profiles_routes, "owner_rule", lambda: rule_box[0])

    class _FakePinnedReach:
        def __init__(self, _store, owner):
            self._owner = owner

        def reaches(self, row):
            return (self._owner is not None and row.get("id") == "tip-1"
                    and "plugin-sso" in self._owner.login_providers)

    monkeypatch.setattr(profiles_routes, "_PinnedReach", _FakePinnedReach)
    monkeypatch.setattr(profiles_routes._ListRowFilter, "matches",
                        lambda self, row, pinned: not (pinned and pinned.reaches(row)))

    r1 = env["client"].get("/api/profiles/sessions?profile=default&limit=50&exclude_pinned=true")
    assert r1.status_code == 200
    assert "tip-1" in _session_ids(r1.json())

    # Change owner_rule() without touching DB files; even within or past TTL, cache must not stay stale.
    rule_box[0] = updated_rule
    r2 = env["client"].get("/api/profiles/sessions?profile=default&limit=50&exclude_pinned=true")
    assert r2.status_code == 200
    assert "tip-1" not in _session_ids(r2.json())
