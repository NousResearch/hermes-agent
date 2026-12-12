"""The /api/profiles/sessions fan-out on processes (card 8909).

The 8919 cache kept its flight locks and signature rules; this file pins that the
MISS path — where the per-profile store reads execute — is behavior-neutral:

* sync mode (pool kill switch) is today's code: same rows, same ``errors`` text and
  order, same "corrupt store degrades, never 500s" rule;
* pool mode produces the IDENTICAL response — same statuses mapped, same error
  strings (the worker runs the same read function), same ordering;
* a warm slice never consults the pool;
* pool failure (``None`` fallback markers) silently re-runs the sync path: no
  missing profile, no phantom error entry;
* a failed read is never cached (t_24d18279 doctrine), so it re-dispatches.

Harness shape is copied from ``test_profiles_sessions_list_cache.py`` (same homes
seam, same storage seed fixtures, same session-token client). The spawn test is the
only one that pays worker import cost; it proves the serialized merge crosses the
process boundary intact (pickle round-trip, no fork-inherited sqlite handles).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tui_gateway import session_list_cache as slc

from hermes_cli import profile_scan_pool as pool
from hermes_cli.web_routers import profiles as profiles_routes


@pytest.fixture
def homes(monkeypatch, tmp_path, _isolate_hermes_home):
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


@pytest.fixture(autouse=True)
def _fresh_caches_and_pool_off(monkeypatch):
    """No test spawns real workers unless it arms the pool explicitly; caches are
    per-test; no live worker pool leaks between tests."""
    monkeypatch.setattr(pool, "_KILL_SWITCH", False)
    slc.reset()
    yield
    slc.reset()
    if pool._executor is not None:
        pool._executor.shutdown(wait=False)
        pool._executor = None


def _seed(home: Path, session_id: str) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli")
        seed_messages(db, session_id, {"role": "user", "content": "hi"})


def _ids(payload) -> set:
    return {row["id"] for row in payload["sessions"]}


def _corrupt(home: Path) -> None:
    (home / "state.db").write_bytes(b"not a sqlite file")


class _InProcessExecutor:
    """Runs the worker entry synchronously through the pool's real submit seam:
    request building, dispatch bookkeeping and outcome mapping all execute as
    with live workers — minus the process boundary."""

    def __init__(self):
        self.submits = 0

    def submit(self, fn, *args):
        from concurrent.futures import Future
        self.submits += 1
        fut: Future = Future()
        try:
            fut.set_result(fn(*args))
        except BaseException as exc:  # health: allow BLE001 -- mirror executor semantics
            fut.set_exception(exc)
        return fut

    def shutdown(self, wait=True, **kwargs):
        pass


def _arm_in_process_pool(monkeypatch):
    ex = _InProcessExecutor()
    monkeypatch.setattr(pool, "_KILL_SWITCH", True)
    monkeypatch.setattr(pool, "_get_executor", lambda: ex)
    return ex


def _arm_real_pool(monkeypatch, outcomes: list):
    monkeypatch.setattr(pool, "_KILL_SWITCH", True)
    monkeypatch.setattr(pool, "_POOL_SIZE", 2)
    real_scan = pool.scan_slices

    def _recording(requests):
        got = real_scan(requests)
        outcomes.append(got)
        return got

    monkeypatch.setattr(pool, "scan_slices", _recording)


# ---------------------------------------------------------------------------
# Sync mode is the demanded synchronous fallback: today's behavior, no pool
# ---------------------------------------------------------------------------

def test_sync_mode_serves_rows_totals_and_no_errors(client, homes):
    _seed(homes["default"], "chat-1")
    _seed(homes["worker"], "worker-1")
    body = client.get("/api/profiles/sessions?limit=20").json()
    assert _ids(body) == {"chat-1", "worker-1"}
    assert body["profile_totals"] == {"default": 1, "worker": 1}
    assert body["errors"] == []


def test_corrupt_store_degrades_not_500s_in_sync_mode(client, homes):
    _seed(homes["default"], "chat-1")
    _corrupt(homes["worker"])
    resp = client.get("/api/profiles/sessions?limit=20")
    assert resp.status_code == 200
    body = resp.json()
    assert _ids(body) == {"chat-1"}
    assert [e["profile"] for e in body["errors"]] == ["worker"]


# ---------------------------------------------------------------------------
# Pool mode: identical response, pool dispatched, warm cache skips the pool
# ---------------------------------------------------------------------------

def test_pool_mode_response_is_identical_to_sync(client, homes, monkeypatch):
    _seed(homes["default"], "chat-1")
    _seed(homes["worker"], "worker-1")
    ex = _arm_in_process_pool(monkeypatch)
    pooled = client.get("/api/profiles/sessions?limit=20").json()
    assert ex.submits == 2  # both profiles really dispatched on the miss path
    monkeypatch.setattr(pool, "_KILL_SWITCH", False)
    slc.reset()
    plain = client.get("/api/profiles/sessions?limit=20").json()
    assert json.dumps(pooled, sort_keys=True) == json.dumps(plain, sort_keys=True)


def test_pool_mode_survives_a_corrupt_store_with_the_same_error_text(client, homes, monkeypatch):
    _seed(homes["default"], "chat-1")
    _corrupt(homes["worker"])
    _arm_in_process_pool(monkeypatch)
    pooled = client.get("/api/profiles/sessions?limit=20").json()
    assert [e["profile"] for e in pooled["errors"]] == ["worker"]
    monkeypatch.setattr(pool, "_KILL_SWITCH", False)
    slc.reset()
    plain = client.get("/api/profiles/sessions?limit=20").json()
    assert pooled["errors"] == plain["errors"]  # byte-identical message text


def test_repeat_poll_never_consults_the_pool(client, homes, monkeypatch):
    _seed(homes["default"], "chat-1")
    _seed(homes["worker"], "worker-1")
    ex = _arm_in_process_pool(monkeypatch)
    first = client.get("/api/profiles/sessions?limit=20").json()
    after_first = ex.submits
    second = client.get("/api/profiles/sessions?limit=20").json()
    assert ex.submits == after_first  # warm caches: zero new dispatches
    assert second == first


def test_distinct_response_key_reuses_warm_slices_without_redispatching(client, homes, monkeypatch):
    """limit=10/offset=10 and limit=20/offset=0 are DIFFERENT assembled entries but
    the same per-profile slice key (per_profile = limit + offset = 20): the second
    poll must rebuild from slice-cache entries, not from the pool."""
    _seed(homes["default"], "chat-1")
    _seed(homes["worker"], "worker-1")
    ex = _arm_in_process_pool(monkeypatch)
    first = client.get("/api/profiles/sessions?limit=20&offset=0").json()
    after_first = ex.submits
    second = client.get("/api/profiles/sessions?limit=10&offset=10").json()
    assert ex.submits == after_first  # slices were hot
    assert second["profile_totals"] == first["profile_totals"]


def test_failed_pool_read_is_never_cached(client, homes, monkeypatch):
    """The failed slice must not park: the next scan re-dispatches ONLY the worker
    profile (the default profile's slice stays warm)."""
    _seed(homes["default"], "chat-1")
    _corrupt(homes["worker"])
    ex = _arm_in_process_pool(monkeypatch)
    first = client.get("/api/profiles/sessions?limit=20").json()
    assert [e["profile"] for e in first["errors"]] == ["worker"]
    after_first = ex.submits
    second = client.get("/api/profiles/sessions?limit=20").json()
    # errors[] responses are never assembled-cached, so the scan re-ran; only the
    # failed profile re-dispatched.
    assert ex.submits == after_first + 1
    assert [e["profile"] for e in second["errors"]] == ["worker"]


def test_fallback_markers_rerun_the_sync_path_with_no_loss(client, homes, monkeypatch):
    _seed(homes["default"], "chat-1")
    _seed(homes["worker"], "worker-1")
    _arm_in_process_pool(monkeypatch)

    def _all_fallback(requests):
        return [None] * len(requests)

    monkeypatch.setattr(pool, "scan_slices", _all_fallback)
    body = client.get("/api/profiles/sessions?limit=20").json()
    assert _ids(body) == {"chat-1", "worker-1"}
    assert body["errors"] == []


# ---------------------------------------------------------------------------
# _slice_read_uncached: the single read truth, side-effect free
# ---------------------------------------------------------------------------

_SCOPED = {"source": None, "sources": None, "exclude_sources": [], "min_message_count": 0,
           "include_archived": False, "archived_only": False, "include_subagents": False}
_COUNT = {"sources": None, "exclude_sources": [], "min_message_count": 0,
          "include_archived": False, "archived_only": False,
          "exclude_children": False, "include_subagents": False}


def _read(profiles_routes, name, home):
    return profiles_routes._slice_read_uncached(
        name, home, scoped=dict(_SCOPED), count_query=dict(_COUNT),
        per_profile=20, order="recent", full=False)


def test_uncached_read_statuses(homes, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=homes["default"])) as db:
        seed_session(db, "chat-1", "cli")
        seed_messages(db, "chat-1", {"role": "user", "content": "hi"})

    ok = _read(profiles_routes, "default", homes["default"])
    assert ok["status"] == "ok" and ok["total"] == 1
    assert {row["id"] for row in ok["rows"]} == {"chat-1"}

    ghost = _read(profiles_routes, "ghost", homes["worker"] / "nope")
    assert ghost["status"] == "missing_file"

    _corrupt(homes["worker"])
    bad = _read(profiles_routes, "worker", homes["worker"])
    assert bad["status"] == "error" and bad["error"]

    monkeypatch.setattr(profiles_routes, "_profile_state_db", lambda home: None)
    assert _read(profiles_routes, "default", homes["default"]) == {"status": "no_location"}


# ---------------------------------------------------------------------------
# The real process boundary: results merge back byte-identical
# ---------------------------------------------------------------------------

def test_real_spawn_workers_merge_identical_results(client, homes, monkeypatch):
    """The only test that pays worker import cost. It MUST prove the pool was
    really used (non-None outcomes): a silent sync fallback would make every
    assertion below vacuous."""
    _seed(homes["default"], "chat-1")
    _seed(homes["worker"], "worker-1")
    outcomes: list = []
    _arm_real_pool(monkeypatch, outcomes)
    body = client.get("/api/profiles/sessions?limit=20").json()
    assert outcomes and outcomes[0] is not None
    assert all(o is not None and o.get("status") == "ok" for o in outcomes[0]), outcomes
    assert _ids(body) == {"chat-1", "worker-1"}
    assert body["errors"] == []
    monkeypatch.setattr(pool, "_KILL_SWITCH", False)
    slc.reset()
    assert client.get("/api/profiles/sessions?limit=20").json() == body
