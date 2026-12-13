"""``/api/profiles/projects/tree`` on the SHARED bounded-staleness cache (t_990f9134).

The route was the last user of the retired ``_polled_fanout_cache`` decorator: a
blocking 5 s TTL behind ONE process-wide refresh lock (a TTL-crossing poll paid the
full every-profile build synchronously; one profile's error parked the whole
fan-out cold for every caller, because an ``errors[]`` payload is never cached).
This suite pins the fold onto ``tui_gateway.session_list_cache.PROJECTS_TREE`` —
the same instance the JSON-RPC twin (``projects.tree``, t_2e52e27b) already rides:

* per-profile entries keyed ``(home, preview_limit, session_limit)`` (the RPC twin's
  4-tuple keys carry a repo-discovery policy tail; this fan-out runs discovery OFF,
  so its entries have none — key length keeps the two shapes distinct);
* signature = the profile's DELTAS GATE + its ``projects.db`` file signature;
* a TTL crossing with nothing PROVEN changed serves the previous slice and lands
  the recompute on ONE background leg per profile key — the request path opens no
  store;
* ONE PROFILE'S ERROR ROW MUST NOT FORCE A SYNCHRONOUS FLEET REBUILD (the card's
  acceptance): a failed profile pays its own re-read each poll, warm siblings keep
  serving — pinned per store path, not by payload equality alone;
* a failed slice is never cached; recovery shows on the very next poll;
* ``bust_profile_tree`` reaches these entries per-home (a sibling profile is NOT
  dropped by a bust);
* scoped ``profile=`` reads ride the SAME per-home entries as the fan-out;
* both kill switches: route-local ``_SIDEBAR_CACHE_TTL_SECONDS`` (shared seam the
  immediacy suites monkeypatch) and the module ``HERMES_SESSION_LIST_CACHE_TTL_S``.

Harness cloned from ``test_profiles_sidebar_shared_cache.py`` (the sibling fold).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from hermes_cli.web_routers import profiles as profiles_routes
from tui_gateway import session_list_cache as slc


@pytest.fixture(autouse=True)
def _fresh_caches():
    slc.reset()
    yield
    slc.reset()


@pytest.fixture
def homes(monkeypatch, tmp_path, _isolate_hermes_home):
    """Default profile home plus one named profile (``Path.home`` seam, PR #121)."""
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = get_hermes_home()
    worker = root / "profiles" / "worker"
    for home in (root, worker):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    return {"default": root, "worker": worker}


@pytest.fixture
def client(homes):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


@pytest.fixture
def open_counts(monkeypatch):
    """Count state.db opens per path through the fan-out read seam."""
    counts: dict[str, int] = {}
    real = profiles_routes._open_session_db_at_path

    def counting_open(db_path, *args, **kwargs):
        counts[str(db_path)] = counts.get(str(db_path), 0) + 1
        return real(db_path, *args, **kwargs)

    monkeypatch.setattr(profiles_routes, "_open_session_db_at_path", counting_open)
    return counts


class _Scheduler:
    """Test seam for the background leg (cloned from test_session_list_cache.py):
    records refresh callables instead of threading them."""

    def __init__(self, monkeypatch):
        self.scheduled = []
        self.total = 0
        monkeypatch.setattr(slc, "_spawn_refresh", self._kick)

    def _kick(self, fn):
        self.total += 1
        self.scheduled.append(fn)

    def run_all(self) -> int:
        n = len(self.scheduled)
        while self.scheduled:
            self.scheduled.pop(0)()
        return n


def _seed(home: Path, session_id: str) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli")
        seed_messages(db, session_id, {"role": "user", "content": "hi"})


#: A fixed past instant (module load time): every _settle_mtime call writes the SAME
#: ns stamp, so a settled file_signature component is stable across repeated settles.
_PAST_NS = (int(time.time()) - 3600) * 10**9


def _settle_mtime(*homes_: Path) -> None:
    """Back-date store files so signatures read SETTLED (never same-tick stamps).
    Covers ``projects.db*`` too: the tree's signature includes its file signature
    (the same seam as the RPC twin's ``_settle_store`` in test_projects_tree_cache)."""
    for home in homes_:
        for pattern in ("state.db*", "projects.db*"):
            for path in sorted(Path(home).glob(pattern)):
                os.utime(path, ns=(_PAST_NS, _PAST_NS))


def _expire_tree_entries(*caches) -> None:
    """Deterministic TTL crossing: back-date every entry's monotonic stamp."""
    for cache in (caches or (slc.PROJECTS_TREE,)):
        for key, (sig, payload, at) in list(cache._entries.items()):
            cache._entries[key] = (sig, payload, at - (slc._CACHE_TTL_SECONDS + 0.1))


def _stored_signatures(cache) -> dict:
    return {key: sig for key, (sig, _payload, _at) in cache._entries.items()}


def _seeded_stores(homes: dict) -> None:
    """Both profiles have a readable store with one row: no errors, cacheable."""
    _seed(homes["default"], "chat-def")
    _seed(homes["worker"], "chat-worker")
    _settle_mtime(homes["default"], homes["worker"])


def _tree_session_ids(payload) -> set:
    """Every session id the tree surfaces: per-project previews plus any lane rows."""
    return {s["id"] for p in payload["projects"]
            for s in (p.get("previewSessions") or [])
            + [s for r in p.get("repos") or [] for g in r.get("groups") or []
               for s in g.get("sessions") or []]}


def _path_counts(open_counts: dict, home: Path) -> int:
    return open_counts.get(str(Path(home) / "state.db"), 0)


# ── The fold: per-profile entries ride PROJECTS_TREE ─────────────────────────


def test_cold_poll_stores_one_entry_per_profile_keyed_home_first(client, homes):
    _seeded_stores(homes)
    first = client.get("/api/profiles/projects/tree").json()
    assert {"chat-def", "chat-worker"} <= _tree_session_ids(first)
    # Contract: active_id is None for the fan-out, projects carry mergeKey, and the
    # response keys are exactly what Desktop parses today.
    assert first["active_id"] is None
    assert set(first) == {"projects", "active_id", "scoped_session_ids", "errors"}
    assert all("mergeKey" in p for p in first["projects"])
    # Entries: per-profile 3-tuples (home, preview_limit, session_limit) — home
    # first so bust_profile_tree's per-home prefix reaches them.
    keys = list(slc.PROJECTS_TREE._entries)
    assert len(keys) == 2
    assert {k[0] for k in keys} == {str(homes["default"]), str(homes["worker"])}
    assert {k[1:] for k in keys} == {(3, 2000)}


def test_ttl_crossing_serves_stale_and_lands_one_leg_per_profile(
        client, homes, open_counts, monkeypatch):
    sched = _Scheduler(monkeypatch)
    _seeded_stores(homes)

    first = client.get("/api/profiles/projects/tree").json()
    assert "chat-def" in _tree_session_ids(first)
    opens_cold = dict(open_counts)
    assert opens_cold  # the cold fan-out really opened both stores

    _expire_tree_entries()
    second = client.get("/api/profiles/projects/tree").json()

    # The request path rebuilt NOTHING (no new opens) and served the previous
    # answer; ONE leg per expired profile key (no assembled layer to kick).
    assert second == first
    assert dict(open_counts) == opens_cold
    assert len(sched.scheduled) == 2

    # The legs land OFF the request path — each re-opens ITS OWN store.
    assert sched.run_all() == 2
    assert _path_counts(open_counts, homes["default"]) > _path_counts(opens_cold, homes["default"])
    assert _path_counts(open_counts, homes["worker"]) > _path_counts(opens_cold, homes["worker"])

    # ...and the next poll is fresh again with no new leg.
    before = sched.total
    third = client.get("/api/profiles/projects/tree").json()
    assert third == first
    assert sched.total == before


def test_message_storm_moves_no_signature_and_costs_zero_opens(
        client, homes, open_counts, monkeypatch):
    """8915 v3 on the tree route: message traffic taps no deltas gate, so a fresh
    poll costs only stats, and a settled re-store is BYTE-IDENTICAL across
    crossings (the anti-flap property).

    Note the ``projects.db`` materialization: the first build opens the projects
    sidecar, whose schema DDL CREATES the file — after the cold poll's signature was
    observed. An entry stamped while the component was ``None`` treats every later
    value as untrustworthy (no PROVEN change, serve), so the first re-store legitimately
    re-stamps; the byte-identity assertion rides the SECOND crossing.
    """
    sched = _Scheduler(monkeypatch)
    _seeded_stores(homes)
    first = client.get("/api/profiles/projects/tree").json()
    assert "chat-def" in _tree_session_ids(first)
    _settle_mtime(*homes.values())  # projects.db exists now — settle it too
    before = dict(open_counts)

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages
    for home, sid in ((homes["default"], "chat-def"), (homes["worker"], "chat-worker")):
        with open_persistence(profile_scope(home=home)) as store:
            seed_messages(store, sid, *[{"role": "user", "content": f"m{i}"} for i in range(50)])

    again = client.get("/api/profiles/projects/tree").json()
    assert again == first
    assert dict(open_counts) == before  # fresh window: stats only

    _expire_tree_entries()
    crossing = client.get("/api/profiles/projects/tree").json()
    assert crossing == first
    assert dict(open_counts) == before  # crossing: stale serve, stats only
    assert sched.run_all() == 2         # the legs pay, off the path
    _settle_mtime(*homes.values())
    restamped = _stored_signatures(slc.PROJECTS_TREE)

    # The landed legs carry the storm state (lastActive/preview follow message
    # time): bounded staleness is the TTL, not permanence. From here the storm
    # is quiet again — the SECOND crossing proves the re-stamps are
    # byte-identical and cost the request path nothing.
    rebuilt = client.get("/api/profiles/projects/tree").json()
    assert rebuilt != first  # the storm really is in the answer now
    _expire_tree_entries()
    assert client.get("/api/profiles/projects/tree").json() == rebuilt
    assert sched.run_all() == 2
    assert _stored_signatures(slc.PROJECTS_TREE) == restamped  # byte-identical


# ── The card's acceptance: one error row never rebuilds the fleet ────────────


def test_one_profile_error_row_does_not_rebuild_the_fleet(client, homes, open_counts):
    _seed(homes["default"], "chat-def")
    _settle_mtime(homes["default"])
    broken = Path(homes["worker"]) / "state.db"
    broken.write_bytes(b"definitely-not-an-sqlite-file")
    _settle_mtime(homes["worker"])

    first = client.get("/api/profiles/projects/tree").json()
    assert [e["profile"] for e in first["errors"]] == ["worker"]
    assert "chat-def" in _tree_session_ids(first)
    after_first = dict(open_counts)
    assert _path_counts(after_first, homes["default"]) == 1

    # The error row is NOT cached fleet-wide: the broken profile pays its OWN
    # re-read again, the healthy one keeps serving from its warm entry. The old
    # decorator cached nothing while any profile errored, so BOTH rebuilt
    # synchronously behind the process-wide refresh lock on every poll.
    second = client.get("/api/profiles/projects/tree").json()
    assert second == first
    after_second = dict(open_counts)
    assert _path_counts(after_second, homes["default"]) == 1        # warm: zero new opens
    assert _path_counts(after_second, homes["worker"]) > _path_counts(after_first, homes["worker"])


def test_failed_profile_slice_is_never_cached_and_recovery_shows_next_poll(client, homes):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    _seed(homes["default"], "chat-def")
    broken = Path(homes["worker"]) / "state.db"
    broken.write_bytes(b"definitely-not-an-sqlite-file")
    first = client.get("/api/profiles/projects/tree").json()
    assert first["errors"]

    broken.unlink()
    with open_persistence(profile_scope(home=homes["worker"])) as db:
        seed_session(db, "chat-worker", "cli")
        seed_messages(db, "chat-worker", {"role": "user", "content": "hi"})
    _settle_mtime(homes["default"], homes["worker"])
    second = client.get("/api/profiles/projects/tree").json()
    assert not second["errors"]
    assert "chat-worker" in _tree_session_ids(second)


# ── Write-side freshness (bust + proven gate change) ─────────────────────────


def test_bust_profile_tree_reaches_the_route_per_home(client, homes, open_counts):
    """A write THIS process made: the bust drops only the written home's entry."""
    _seeded_stores(homes)
    first = client.get("/api/profiles/projects/tree").json()
    assert "chat-bust" not in _tree_session_ids(first)
    before = dict(open_counts)

    _seed(homes["worker"], "chat-bust")  # still RACY: only the bust can make it honest
    slc.bust_profile_tree(homes["worker"])

    second = client.get("/api/profiles/projects/tree").json()
    assert "chat-bust" in _tree_session_ids(second)
    assert _path_counts(open_counts, homes["worker"]) > _path_counts(before, homes["worker"])
    # Per-home prefix bust: the sibling profile's entry survives the bust untouched.
    assert _path_counts(open_counts, homes["default"]) == _path_counts(before, homes["default"])


def test_settled_membership_commit_visible_on_the_very_next_poll(client, homes):
    _seeded_stores(homes)
    first = client.get("/api/profiles/projects/tree").json()
    assert "chat-late" not in _tree_session_ids(first)

    _seed(homes["worker"], "chat-late")
    _settle_mtime(homes["worker"])  # settled: the gate move is PROVEN

    second = client.get("/api/profiles/projects/tree").json()
    assert "chat-late" in _tree_session_ids(second)


# ── Scoped reads share the fan-out's entries; keys per params ────────────────


def test_scoped_profile_read_shares_the_fanout_entries(client, homes, open_counts):
    """The card: ``profile=`` reads stay on the SAME per-home entries."""
    _seeded_stores(homes)
    scoped = client.get("/api/profiles/projects/tree", params={"profile": "worker"}).json()
    assert _tree_session_ids(scoped) == {"chat-worker"}
    # The scoped read opened ONLY worker's store and cached worker's entry.
    assert _path_counts(open_counts, homes["worker"]) == 1
    assert _path_counts(open_counts, homes["default"]) == 0

    full = client.get("/api/profiles/projects/tree").json()
    assert {"chat-def", "chat-worker"} <= _tree_session_ids(full)
    # Worker rode its warm entry (no second open); default paid its own cold read.
    assert _path_counts(open_counts, homes["worker"]) == 1
    assert _path_counts(open_counts, homes["default"]) == 1


def test_distinct_limit_params_get_distinct_entries(client, homes, open_counts):
    _seeded_stores(homes)
    a = client.get("/api/profiles/projects/tree", params={"preview_limit": 1}).json()
    assert len(slc.PROJECTS_TREE._entries) == 2
    b = client.get("/api/profiles/projects/tree", params={"preview_limit": 2}).json()
    assert len(slc.PROJECTS_TREE._entries) == 4  # per (home, preview_limit, session_limit)
    assert all(len(p.get("previewSessions") or []) <= 1 for p in a["projects"])
    assert all(len(p.get("previewSessions") or []) <= 2 for p in b["projects"])
    # Same params again: warm, no new opens (snapshot AFTER poll 2 paid its own cold scan).
    warm = dict(open_counts)
    client.get("/api/profiles/projects/tree", params={"preview_limit": 1})
    assert dict(open_counts) == warm


# ── Kill switches (doctrine pinned by the sidebar twin) ──────────────────────


def test_route_local_kill_switch_bypasses_everything(client, homes, open_counts, monkeypatch):
    _seeded_stores(homes)
    monkeypatch.setattr(profiles_routes, "_SIDEBAR_CACHE_TTL_SECONDS", 0.0)
    client.get("/api/profiles/projects/tree")
    cold = dict(open_counts)
    client.get("/api/profiles/projects/tree")
    assert sum(open_counts.values()) == sum(cold.values()) * 2  # every poll pays the full scan
    assert not slc.PROJECTS_TREE._entries  # the bypass never parks entries


def test_shared_kill_switch_bypasses_the_entries(client, homes, open_counts, monkeypatch):
    _seeded_stores(homes)
    monkeypatch.setattr(slc, "_CACHE_TTL_SECONDS", 0.0)
    client.get("/api/profiles/projects/tree")
    cold = dict(open_counts)
    client.get("/api/profiles/projects/tree")
    assert sum(open_counts.values()) == sum(cold.values()) * 2
