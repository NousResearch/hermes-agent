"""``projects.tree`` response cache (card 8919): a repeat poll rebuilds nothing.

The tree fans over up to ``session_limit`` sessions per call and resolves every cwd;
the SQL is cheap, the GIL-serialized Python around it is the cost. These tests pin the
house cache contract on the live dispatch handler: repeat poll = one build; a store
write settles inside the racy window and is picked up at the TTL crossing (bounded
staleness, exactly the sidebar's ``_SIDEBAR_CACHE_TTL_SECONDS`` value); distinct params
get distinct entries; TTL 0 disables everything.
"""

from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tui_gateway import server
from tui_gateway import session_list_cache as slc


@pytest.fixture(autouse=True)
def _fresh_caches():
    slc.reset()
    yield
    slc.reset()


@pytest.fixture(autouse=True)
def _fast_git_probe(monkeypatch):
    """Same seam as test_projects_rpc: cheap .git-directory check instead of git probes."""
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


def _call(method, params=None):
    handler = server._methods[method]
    resp = handler(1, params or {})
    assert "error" not in resp, resp.get("error")
    return resp["result"]


@contextlib.contextmanager
def _serving_launch_profile(launch_home: Path, monkeypatch):
    """Run handlers as a backend launched under ``launch_home`` and count tree builds."""
    from persistence_assembly import open_persistence, profile_scope

    token = set_hermes_home_override(launch_home)
    prev_db, prev_error, prev_home = server._db, server._db_error, server._hermes_home
    server._hermes_home = launch_home
    server._db = open_persistence(profile_scope(home=launch_home), eager=True)
    server._db_error = None

    builds = []
    real = server._build_project_tree

    def counting_build(db, **kwargs):
        builds.append(1)
        return real(db, **kwargs)

    monkeypatch.setattr(server, "_build_project_tree", counting_build)
    try:
        yield builds
    finally:
        monkeypatch.undo()
        server._db.close()
        server._db, server._db_error, server._hermes_home = prev_db, prev_error, prev_home
        reset_hermes_home_override(token)


def _seed_session(home: Path, session_id: str, cwd: Path) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli", cwd=str(cwd))
        seed_messages(db, session_id, {"role": "user", "content": f"hello from {session_id}"})


def _tree_session_rows(payload) -> dict:
    """The session rows the tree surfaces, by id: the per-project previews (lanes carry
    no rows on this hydrate=False path) plus any lane rows."""
    return {s["id"]: s for p in payload["projects"]
            for s in (p.get("previewSessions") or [])
            + [s for r in p.get("repos") or [] for g in r.get("groups") or []
               for s in g.get("sessions") or []]}


def _tree_session_ids(payload) -> set:
    return set(_tree_session_rows(payload))


def _settle_store(home: Path) -> None:
    """Backdate the store files' mtimes past the racy window: the last write becomes a
    SETTLED (provable) signature change — the same os.utime seam as
    test_session_list_cache.TestFileSignature, deterministic without wall-clock sleep."""
    past = (int(time.time()) - 60) * 1_000_000_000
    for name in ("state.db", "state.db-wal", "projects.db"):
        path = home / name
        if path.exists():
            os.utime(path, ns=(past, past))


def _expire_tree_entries() -> None:
    """Sanctioned TTL crossing: back-date every entry's own monotonic stamp (the same
    seam as tests/tui_gateway/test_profile_roster_recompute_floor.py), so the boundary
    is crossed deterministically without a wall-clock sleep."""
    for cache in (slc.PROJECTS_TREE, slc.PROFILES_SESSIONS, slc.PROFILES_SESSION_ROWS,
                  slc.API_SESSIONS):
        for key, (sig, payload, at) in list(cache._entries.items()):
            cache._entries[key] = (sig, payload, at - (slc._CACHE_TTL_SECONDS + 0.1))


def _drop_pending_gate_events(home: Path) -> None:
    """Simulate a DROPPED tombstone — the failure mode the deltas door itself documents
    (persistence/sqlite/deltas.py: a writer busy past 1 s drops the event; the TTL is
    the only backstop): empty the deltas table through the sanctioned seam and freeze
    the file's stat back to the value the cached tree entry already carries, so the
    write committed since the last poll is INVISIBLE to the deltas gate. In that
    regime the same-request tree bust is the only signal that invalidates the entry —
    on a quiet store the gate would prove the move and mask a missing bust entirely.
    A correct same-request bust leaves no entry for this home at all: then there is
    nothing to freeze and the helper is a no-op."""
    from persistence_assembly import consume_session_deltas

    consume_session_deltas(home / "state.db")
    for key, (sig, _payload, _at) in list(slc.PROJECTS_TREE._entries.items()):
        if key[0] != str(home):
            continue
        stat = (home / "session_deltas.db").stat()
        # The stat restore is only sound while size and inode still match what the
        # entry recorded (the tombstone rode existing pages); page-granular growth
        # would be a proven gate move — fail loud rather than vacuously green.
        assert (stat.st_size, stat.st_ino) == (sig[0][1], sig[0][2]), \
            "deltas DB grew past the recorded stat; the gate would prove the change"
        os.utime(home / "session_deltas.db", ns=(sig[0][0], sig[0][0]))


def test_repeated_tree_poll_builds_once(tmp_path, monkeypatch):
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        first = _call("projects.tree", {"session_limit": 50})
        second = _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 1
        assert second == first
        assert "s1" in _tree_session_ids(first)


def test_tree_picks_up_a_new_session_next_poll(tmp_path, monkeypatch):
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        _settle_store(home)  # the entry must be stored under a SETTLED signature
        _call("projects.tree", {"session_limit": 50})

        _seed_session(home, "s2", repo)
        # 8915 v3: the create committed a tombstone, and the deltas gate — not
        # state.db's racy stat — decides the rebuild. The new session is visible on
        # the NEXT poll even while the state.db write is still inside the racy mtime
        # window (the 8919 "bounded stale until the crossing" era is over: membership
        # never waits for the backstop; under SWR the moved gate is a PROVEN settled
        # mismatch, so the synchronous rebuild happens at ANY age).
        fresh = _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 2
        assert {"s1", "s2"} <= _tree_session_ids(fresh)


def test_tree_ttl_crossing_under_drift_serves_stale_then_refreshes(tmp_path, monkeypatch):
    """The SWR crossing leg on the GATE design (folded from t_2e52e27b's churn test):
    the store-stat churn that forced the background refresh can no longer reach this
    path — the tree does not ride state.db's stat. The same shape REMAINS for the
    audit-drift class: a write that declared no tombstone leaves the gate
    settled-equal, nothing is PROVEN changed, the crossing RESPONSE is the previous
    tree, and the recompute lands on the background leg (inline in the test — the
    request served before it ran)."""
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)
    monkeypatch.setattr(slc, "_spawn_refresh", lambda fn: fn())  # deterministic leg

    with _serving_launch_profile(home, monkeypatch) as builds:
        _call("projects.tree", {"session_limit": 50})
        import sqlite3
        raw = sqlite3.connect(home / "state.db")  # a writer that declared NOTHING
        raw.execute(
            "INSERT INTO sessions (id, source, started_at, message_count, cwd) "
            "VALUES ('s2', 'cli', 1, 1, ?)", (str(repo),),
        )
        raw.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) "
            "VALUES ('s2', 'user', 'drifted', 1.0)"
        )
        raw.commit()
        raw.close()

        _expire_tree_entries()
        crossing = _call("projects.tree", {"session_limit": 50})
        assert "s2" not in _tree_session_ids(crossing)  # gate settled: served stale
        assert len(builds) == 2  # the leg ran off the response path (inline stand-in)

        fresh = _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 2  # served from the refreshed entry — no third build
        assert {"s1", "s2"} <= _tree_session_ids(fresh)


def test_tree_cache_keyed_by_params(tmp_path, monkeypatch):
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        _call("projects.tree", {"session_limit": 50})
        _call("projects.tree", {"session_limit": 51})
        assert len(builds) == 2


def test_tree_cache_kill_switch_ttl_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(slc, "_CACHE_TTL_SECONDS", 0.0)
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        _call("projects.tree", {"session_limit": 50})
        _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 2
        assert not slc.PROJECTS_TREE._entries


def test_tree_projects_db_write_shows_on_the_next_poll(tmp_path, monkeypatch):
    """The tree reads ``projects.db`` too, and a projects mutation THIS process served
    BUSTS the profile's cache entries (t_2e52e27b hard requirement #2): the write is
    visible on the very next poll — no TTL wait, because Vory's write path cannot
    tolerate fighting a ghost."""
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        first = _call("projects.tree", {"session_limit": 50})
        _call("projects.create", {"name": "Demo", "folders": [str(repo)], "use": True})

        second = _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 2  # bust forced a synchronous rebuild inside the poll
        assert [p["id"] for p in second["projects"]] != [p["id"] for p in first["projects"]]


def test_session_archive_shows_on_the_next_poll(tmp_path, monkeypatch):
    """A session mutation THIS process served busts the tree the same way: archive ->
    the next poll is without it (and unarchive would put it back; same seam)."""
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        first = _call("projects.tree", {"session_limit": 50})
        assert "s1" in _tree_session_ids(first)

        _call("session.archive", {"session_id": "s1", "archived": True})
        second = _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 2
        assert "s1" not in _tree_session_ids(second)


def test_session_title_rename_shows_on_the_next_poll(tmp_path, monkeypatch):
    """Review r1 finding 1: ``title`` IS tree content (the live fleet ROWKEYS carry it),
    so the legacy direct-RPC rename surface must bust the same request like every other
    tree-shape mutator (t_2e52e27b hard requirement #2). The canonical ``session.mutate``
    rename already busted via ``_TREE_SHAPE_OPS``; ``session.title`` was the hole."""
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        first = _call("projects.tree", {"session_limit": 50})
        assert _tree_session_rows(first)["s1"]["title"] != "Renamed"

        # session.title is session-scoped: it resolves the LIVE runtime id. Same
        # injection seam as test_tui_gateway_server's title tests — the write below
        # still goes through the real persistence into the store the tree reads.
        server._sessions["s1"] = {"session_key": "s1"}
        try:
            _call("session.title", {"session_id": "s1", "title": "Renamed"})
        finally:
            server._sessions.pop("s1", None)

        second = _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 2  # the bust forces a synchronous rebuild inside the poll
        assert _tree_session_rows(second)["s1"]["title"] == "Renamed"


@pytest.mark.parametrize("rpc_method,rpc_flags", [
    ("session.archive", {"archived": True}),
    ("session.set_hidden", {"hidden": True}),
])
def test_live_session_mutation_busts_the_owning_profile_tree(tmp_path, monkeypatch,
                                                             rpc_method, rpc_flags):
    """Multiplex live tier: the write lands in the SESSION's own home (``_session_db``
    is profile-aware), so the bust must target that home too. A bust that resolves
    params/launch (no ``profile`` param -> launch home) leaves the hosted secondary's
    ``projects.tree`` entry serving stale archived/hidden state for the 2xTTL ghost
    window — the same shape ``session.title`` fixed in review r2 (467e214cf6).

    The ghost is pinned in the regime where the bust is the ONLY invalidation signal:
    the deltas gate cannot see the write (dropped tombstone, the failure mode
    persistence/sqlite/deltas.py documents). On a quiet store the gate proves the move
    and rebuilds on its own, masking a mis-aimed bust entirely (probe, this card)."""
    launch = tmp_path / "launch"
    launch.mkdir()
    secondary = tmp_path / "secondary"
    secondary.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(secondary, "sB", repo)
    _settle_store(secondary)
    monkeypatch.setattr(server, "_profile_home", lambda p: secondary if p == "b" else None)

    with _serving_launch_profile(launch, monkeypatch) as builds:
        first = _call("projects.tree", {"profile": "b", "session_limit": 50})
        assert "sB" in _tree_session_ids(first)
        _call("projects.tree", {"profile": "b", "session_limit": 50})
        assert len(builds) == 1  # warm: the entry is cached under SECONDARY's home

        # A live runtime of a hosted secondary profile, no ``profile`` param: the
        # live-tier write goes through _session_db(session) -> secondary's store,
        # while the unfixed bust resolves to the launch home's cache entry.
        server._sessions["sB"] = {"session_key": "sB", "profile_home": str(secondary)}
        try:
            _call(rpc_method, {"session_id": "sB", **rpc_flags})
        finally:
            server._sessions.pop("sB", None)
        _drop_pending_gate_events(secondary)

        second = _call("projects.tree", {"profile": "b", "session_limit": 50})
        assert len(builds) == 2  # the bust must land on SECONDARY's home entry
        assert "sB" not in _tree_session_ids(second)  # and the next poll shows the flag


def test_tree_treats_an_unopenable_profile_store_as_transient(tmp_path, monkeypatch):
    """Parity (t_2e52e27b hard requirement #3): the old seam answered an unopenable
    profile store with the transient empty-tree payload (``_profile_db`` caught the
    open failure and yielded None; the desktop reads that as ``not ready yet``).
    The browse-reader swap raises the typed ``StoreUnavailable`` — same bucket: a
    transient error shape, never an RPC error, and never cached (the signature
    cannot vouch for a store it could not open)."""
    launch_home = tmp_path / "launch"
    launch_home.mkdir()
    ghost_home = tmp_path / "homes" / "ghost"
    ghost_home.mkdir(parents=True)  # a real profile dir with NO state.db
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir",
        lambda name: ghost_home if name == "ghost" else tmp_path / "homes" / "missing" / name,
    )

    with _serving_launch_profile(launch_home, monkeypatch):
        result = _call("projects.tree", {"profile": "ghost", "session_limit": 50})
        assert result == {"projects": [], "active_id": None, "scoped_session_ids": []}
        assert not slc.PROJECTS_TREE._entries  # a transient answer is never cached


def test_tree_cold_and_warm_payloads_are_identical(tmp_path, monkeypatch):
    """Parity (t_2e52e27b hard requirement #3): the cache MEMOIZES, never transforms —
    the warm payload must be equal to the cold one, key for key."""
    home = tmp_path / "launch"
    home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_session(home, "s1", repo)
    _seed_session(home, "s2", repo)

    with _serving_launch_profile(home, monkeypatch) as builds:
        cold = _call("projects.tree", {"session_limit": 50})
        warm = _call("projects.tree", {"session_limit": 50})
        assert len(builds) == 1
        assert warm == cold
