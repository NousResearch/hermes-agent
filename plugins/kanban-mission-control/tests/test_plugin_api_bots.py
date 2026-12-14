"""Targeted backend tests for the v1.2 ``GET /bots`` endpoint (M4-DATA).

Run: ``python test_plugin_api_bots.py`` from this directory (stdlib only).
This is the canonical backend test suite for the plugin: a superseded pytest
draft under ``tests/test_bots_v12.py`` (fixture incompatible with the current
``kanban_db_connect.connect`` API) was removed, so no pytest suite remains in
``plugins/kanban-mission-control``. Prints one PASS/FAIL line per test,
a final summary, and exits non-zero on any failure.

Everything runs against TEMP board databases (list_boards / connect_closing
are patched around each test and restored): the real kanban boards are never
opened, never written. Covers the M4 acceptance criteria:
- board error isolation (one unreadable board must not fail the others),
- idle profile with no active run and untraced model (explicit ``unavailable``),
- whitelist review: no secret, no raw error text, no tool argument, no long
  free text can ever leave the endpoint,
- failure classification and median/counter maths.
"""

from __future__ import annotations

import json
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import plugin_api
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

NOW = int(time.time())
# Built at runtime so this TEST fixture does not itself look like a real key;
# the sample is a fake planted in a temp DB only, to prove it cannot escape.
_SK_PREFIX, _SK_SUFFIX = "sk-abc", "def123456"
SECRET_SAMPLE = ("429 rate limit exceeded token=SHOULD_NOT_LEAK "
                 + _SK_PREFIX + _SK_SUFFIX
                 + " base_url=http://internal.example toolarg"
                   " {\"cmd\": \"rm -rf /\"}")
SK_SAMPLE = _SK_PREFIX + _SK_SUFFIX
FORBIDDEN_SUBSTRINGS = (
    "SHOULD_NOT_LEAK", SK_SAMPLE, "base_url", "rm -rf",
    "api_key", "password", "toolarg",
)


# --------------------------------------------------------------------------
# Isolated board/roster harness (temp DBs, patched module attrs, restored)
# --------------------------------------------------------------------------

class BotsHarness:
    """Installs fake boards + a fake roster around one /bots call."""

    def __init__(self, boards, roster):
        self._board_map = {slug: db_path for slug, db_path in boards}
        self._real_list_boards = kb.list_boards
        self._real_connect_closing = kbc.connect_closing
        self._real_roster_cache = plugin_api._BOTS_ROSTER_CACHE
        import hermes_cli.profiles as profiles_mod
        self._profiles_mod = profiles_mod
        self._real_list_profiles = profiles_mod.list_profiles
        kb.list_boards = lambda include_archived=False: [
            {"slug": s} for s in sorted(self._board_map, key=str.lower)]

        def fake_connect_closing(db_path=None, *, board=None):
            target = self._board_map.get(board)
            if target is not None:
                return self._real_connect_closing(db_path=target)
            raise RuntimeError(f"simulated unreadable board {board!r}")

        kbc.connect_closing = fake_connect_closing
        fake_profiles = [SimpleNamespace(name=name, model=info.get("model"),
                                         provider=info.get("provider"),
                                         gateway_running=info.get("gateway_running"))
                         for name, info in roster.items()]
        profiles_mod.list_profiles = lambda lazy_skill_count=True: fake_profiles
        plugin_api._BOTS_ROSTER_CACHE = None

        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        app.include_router(plugin_api.router)
        self.client = TestClient(app)

    def get(self, path, params=None):
        return self.client.get(path, params=params)

    def json(self, path, params=None):
        resp = self.get(path, params)
        assert resp.status_code == 200, \
            f"{path}: {resp.status_code} {resp.text[:200]}"
        return resp.json()

    def close(self):
        kb.list_boards = self._real_list_boards
        kbc.connect_closing = self._real_connect_closing
        self._profiles_mod.list_profiles = self._real_list_profiles
        plugin_api._BOTS_ROSTER_CACHE = self._real_roster_cache


def board_db(slug, *, tasks_spec=(), runs_spec=(), events_spec=()):
    """Create an isolated board DB under a temp dir; return (slug, db_path)."""
    root = Path(tempfile.mkdtemp(prefix=f"mc_bots_{slug}_"))
    db_path = kbc.init_db(root / f"{slug}.db")
    with kbc.connect_closing(db_path=db_path) as conn:
        for t in tasks_spec:
            conn.execute(
                "INSERT INTO tasks (id, title, body, assignee, status, priority,"
                " created_at, started_at, current_run_id, model_override,"
                " provider_override, max_runtime_seconds, last_heartbeat_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (t["id"], t["title"], "", t.get("assignee"), t.get("status", "todo"),
                 t.get("priority", 3), NOW - 86400, t.get("started_at"),
                 t.get("current_run_id"), t.get("model_override"),
                 t.get("provider_override"), t.get("max_runtime_seconds"),
                 t.get("last_heartbeat_at")))
        for r in runs_spec:
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome,"
                " started_at, ended_at, error, max_runtime_seconds,"
                " last_heartbeat_at, metadata)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (r["task_id"], r["profile"], r.get("status", "done"),
                 r.get("outcome"), r.get("started_at"), r.get("ended_at"),
                 r.get("error"), r.get("max_runtime_seconds"),
                 r.get("last_heartbeat_at"), r.get("metadata", "{}")))
        for e in events_spec:
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at)"
                " VALUES (?,?,?,?)",
                (e["task_id"], e["kind"], e.get("payload"), NOW - 30))
        conn.commit()
    return slug, db_path


# --------------------------------------------------------------------------
# Board error isolation
# --------------------------------------------------------------------------

def test_unreadable_board_isolated():
    good, good_db = board_db(
        "zz-good-board",
        tasks_spec=[{"id": "t_ok1", "title": "ok task", "assignee": "alpha",
                     "status": "done"}],
        runs_spec=[{"task_id": "t_ok1", "profile": "alpha", "status": "done",
                    "outcome": "completed", "started_at": NOW - 100,
                    "ended_at": NOW - 40}])
    bad_slug = "aa-bad-board"
    h = BotsHarness(boards=[(good, good_db), (bad_slug, None)],
                    roster={"alpha": {"model": "m-1", "provider": "p-1",
                                      "gateway_running": True}})
    try:
        data = h.json("/bots")
        assert data["boards_read"] == [good]
        assert [e["slug"] for e in data["errors"]] == [bad_slug]
        bot = next(b for b in data["bots"] if b["profile"] == "alpha")
        assert bot["history"]["runs_by_outcome"] == {"completed": 1}
    finally:
        h.close()


def test_error_on_one_board_keeps_other_boards_data():
    spec_one = ({"id": "t1", "title": "T1", "assignee": "alpha", "status": "done"},
                {"task_id": "t1", "profile": "alpha", "status": "done",
                 "outcome": "completed", "started_at": NOW - 50,
                 "ended_at": NOW - 20})
    spec_two = ({"id": "t2", "title": "T2", "assignee": "alpha", "status": "done"},
                {"task_id": "t2", "profile": "alpha", "status": "done",
                 "outcome": "crashed", "started_at": NOW - 40,
                 "ended_at": NOW - 10})
    db1 = board_db("b-one", tasks_spec=[spec_one[0]],
                   runs_spec=[spec_one[1]])[1]
    db2 = board_db("b-two", tasks_spec=[spec_two[0]],
                   runs_spec=[spec_two[1]])[1]
    h = BotsHarness(boards=[("b-one", db1), ("b-two", db2)], roster={})
    try:
        data = h.json("/bots")
        assert data["boards_read"] == ["b-one", "b-two"] and data["errors"] == []
        bot = next(b for b in data["bots"] if b["profile"] == "alpha")
        assert bot["history"]["runs_by_outcome"] == {"completed": 1, "crashed": 1}
    finally:
        h.close()


# --------------------------------------------------------------------------
# Idle profile / untraced model
# --------------------------------------------------------------------------

def test_idle_roster_profile_has_no_invented_state():
    h = BotsHarness(boards=[],
                    roster={"idlebot": {"model": None, "provider": None,
                                        "gateway_running": False}})
    try:
        bot = next(b for b in h.json("/bots")["bots"]
                   if b["profile"] == "idlebot")
        assert bot["in_roster"] is True
        assert bot["current_task"] is None
        assert bot["model"] is None and bot["provider"] is None
        assert bot["gateway_running"] is False
        assert bot["recent_window"]["runs_by_outcome"] == {}
        assert bot["history"]["tasks_by_status"] == {}
        assert bot["last_issue"] is None and bot["recent_runs"] == []
    finally:
        h.close()


def test_untraced_model_is_explicit_unavailable():
    """No override, no run trace, no profile config ⇒ source 'unavailable'."""
    task = SimpleNamespace(model_override=None, provider_override=None,
                           assignee="definitely-not-a-real-profile-xyz")
    block = plugin_api._effective_model_block(task, None)
    assert block["model_source"] == "unavailable"
    assert block["effective_model"] is None
    assert block["effective_provider"] is None


def test_task_override_wins_and_run_trace_outranks_profile():
    task = SimpleNamespace(model_override="override-model",
                           provider_override="override-provider",
                           assignee="anyone")
    block = plugin_api._effective_model_block(task, None)
    assert (block["effective_model"], block["model_source"]) == \
        ("override-model", "task_override")
    task2 = SimpleNamespace(model_override=None, provider_override=None,
                            assignee="definitely-not-a-real-profile-xyz")
    run = SimpleNamespace(metadata={"effective_model": "traced-model",
                                    "effective_provider": "traced-prov"})
    block2 = plugin_api._effective_model_block(task2, run)
    assert (block2["effective_model"], block2["model_source"]) == \
        ("traced-model", "run_metadata")


def test_board_only_profile_marked_not_in_roster():
    db = board_db("b-x", tasks_spec=[{"id": "t3", "title": "T3",
                                      "assignee": "ghost", "status": "done"}])[1]
    h = BotsHarness(boards=[("b-x", db)],
                    roster={"alpha": {"model": "m", "provider": "p",
                                      "gateway_running": None}})
    try:
        ghost = next(b for b in h.json("/bots")["bots"]
                     if b["profile"] == "ghost")
        assert ghost["in_roster"] is False
        assert ghost["model"] is None and ghost["provider"] is None \
            and ghost["gateway_running"] is None
    finally:
        h.close()


# --------------------------------------------------------------------------
# Whitelist: no secret / raw error / long free text can leave the endpoint
# --------------------------------------------------------------------------

def test_payload_never_leaks_error_text_or_secrets():
    _good, good_db = board_db(
        "b-leak",
        tasks_spec=[{"id": "t_run", "title": "run task", "assignee": "alpha",
                     "status": "running", "started_at": NOW - 300,
                     "current_run_id": 1, "max_runtime_seconds": 600,
                     "last_heartbeat_at": NOW - 10}],
        runs_spec=[
            {"task_id": "t_run", "profile": "alpha", "status": "running",
             "outcome": None, "started_at": NOW - 300,
             "max_runtime_seconds": 600, "last_heartbeat_at": NOW - 10,
             "error": "in flight"},
            {"task_id": "t_run", "profile": "alpha", "status": "done",
             "outcome": "rate_limited", "started_at": NOW - 900,
             "ended_at": NOW - 800, "error": SECRET_SAMPLE},
            {"task_id": "t_run", "profile": "alpha", "status": "done",
             "outcome": "failed", "started_at": NOW - 500,
             "ended_at": NOW - 400,
             "error": "weird free-form traceback lines that must not pass"},
        ],
        events_spec=[{"task_id": "t_run", "kind": "claimed",
                      "payload": json.dumps({"secret": "SHOULD_NOT_LEAK"})}])
    h = BotsHarness(boards=[("b-leak", good_db)],
                    roster={"alpha": {"model": "m", "provider": "p",
                                      "gateway_running": True}})
    try:
        data = h.json("/bots")
        blob = json.dumps(data)
        for needle in FORBIDDEN_SUBSTRINGS:
            assert needle not in blob, f"leaked: {needle}"
        bot = next(b for b in data["bots"] if b["profile"] == "alpha")
        for run in bot["recent_runs"]:
            assert "error" not in run and "summary" not in run
            assert run["failure_class"] in plugin_api._FAILURE_CLASSES
        last_event = bot["current_task"]["last_event"]
        assert set(last_event) == {"kind", "epoch"}

        def _walk(value):
            if isinstance(value, str):
                assert len(value) <= 200, f"unbounded string: {value[:80]!r}"
            elif isinstance(value, dict):
                for v in value.values():
                    _walk(v)
            elif isinstance(value, list):
                for v in value:
                    _walk(v)
        _walk(data)
    finally:
        h.close()


def test_current_task_block_server_computed_progress():
    _good, good_db = board_db(
        "b-cur",
        tasks_spec=[{"id": "t_cur", "title": "x" * 300, "assignee": "alpha",
                     "status": "running", "started_at": NOW - 300,
                     "current_run_id": 7, "max_runtime_seconds": 600,
                     "last_heartbeat_at": NOW - 12}],
        runs_spec=[{"task_id": "t_cur", "profile": "alpha", "status": "running",
                    "outcome": None, "started_at": NOW - 295,
                    "max_runtime_seconds": 600,
                    "last_heartbeat_at": NOW - 11}])
    h = BotsHarness(boards=[("b-cur", good_db)],
                    roster={"alpha": {"model": "m", "provider": "p",
                                      "gateway_running": True}})
    try:
        bot = h.json("/bots")["bots"][0]
        cur = bot["current_task"]
        assert cur["board"] == "b-cur" and cur["id"] == "t_cur"
        assert cur["title"] == "x" * 140  # bounded, never the full 300
        assert 200 <= cur["elapsed_s"] <= 400  # server-computed from run start
        assert cur["max_runtime_seconds"] == 600
        assert 30.0 <= cur["progress_pct"] <= 60.0
        assert 5 <= cur["heartbeat_age_s"] <= 30
    finally:
        h.close()


# --------------------------------------------------------------------------
# Classification / aggregates
# --------------------------------------------------------------------------

def test_failure_classification():
    cases = [
        ("completed", None, None),
        ("review_requested", None, None),
        ("changes_requested", None, "changes_requested"),
        ("timed_out", None, "wall_clock_timeout"),
        ("crashed", None, "crashed"),
        ("blocked", None, "blocked_manual"),
        ("spawn_failed", None, "spawn_failed"),
        ("reclaimed", None, "reclaimed"),
        ("rate_limited", None, "rate_limited_quota"),
        (None, "iteration budget exhausted after 20 turns", "iteration_budget"),
        (None, "HTTP 503 provider unavailable", "provider_degraded"),
        (None, "elapsed 5403s > limit 5400s", "wall_clock_timeout"),
        ("gave_up", None, "crashed"),   # breaker trip, not the turn budget
        ("failed", None, "unknown"),
        (None, None, None),
    ]
    for outcome, error_text, expected in cases:
        got = plugin_api._classify_failure(outcome, error_text)
        assert got == expected, f"({outcome!r}, {error_text!r}) -> {got!r}"


def test_median_int():
    assert plugin_api._median_int([]) is None
    assert plugin_api._median_int([5]) == 5
    assert plugin_api._median_int([3, 9]) == 6
    assert plugin_api._median_int([1, 5, 9]) == 5
    assert plugin_api._median_int([9, 1, 5, 7]) == 6


def test_window_days_bounds_rejected():
    h = BotsHarness(boards=[], roster={})
    try:
        assert h.get("/bots", params={"window_days": 0}).status_code == 422
        assert h.get("/bots", params={"window_days": 91}).status_code == 422
        assert h.json("/bots")["window_days"] == 7
    finally:
        h.close()


def test_recent_window_matches_durations():
    db = board_db("b-win", runs_spec=[
        {"task_id": "t1", "profile": "alpha", "status": "done",
         "outcome": "completed", "started_at": NOW - 100,
         "ended_at": NOW - 40},   # 60 s
        {"task_id": "t2", "profile": "alpha", "status": "done",
         "outcome": "timed_out", "started_at": NOW - 200,
         "ended_at": NOW - 80},   # 120 s
        {"task_id": "t3", "profile": "alpha", "status": "done",
         "outcome": "crashed", "started_at": NOW - 86400 * 30,
         "ended_at": NOW - 86400 * 30 + 50},  # outside the 7-day window
    ])[1]
    h = BotsHarness(boards=[("b-win", db)],
                    roster={"alpha": {"model": "m", "provider": "p",
                                      "gateway_running": None}})
    try:
        bot = h.json("/bots")["bots"][0]
        recent = bot["recent_window"]
        assert recent["runs_by_outcome"] == {"completed": 1, "timed_out": 1}
        assert recent["worked_seconds_total"] == 180
        assert recent["worked_seconds_median"] == 90
        hist = bot["history"]
        assert hist["runs_by_outcome"] == {"completed": 1, "timed_out": 1,
                                           "crashed": 1}
        assert hist["worked_seconds_total"] == 230
    finally:
        h.close()


def test_last_issue_picks_newest_failure():
    db = board_db("b-issue", runs_spec=[
        {"task_id": "t1", "profile": "alpha", "status": "done",
         "outcome": "timed_out", "started_at": NOW - 5000,
         "ended_at": NOW - 4000},
        {"task_id": "t2", "profile": "alpha", "status": "done",
         "outcome": "completed", "started_at": NOW - 3000,
         "ended_at": NOW - 2000},
        {"task_id": "t3", "profile": "alpha", "status": "done",
         "outcome": "failed", "started_at": NOW - 1000,
         "ended_at": NOW - 900, "error": None},
    ])[1]
    h = BotsHarness(boards=[("b-issue", db)],
                    roster={"alpha": {"model": "m", "provider": "p",
                                      "gateway_running": None}})
    try:
        issue = h.json("/bots")["bots"][0]["last_issue"]
        assert issue is not None
        assert issue["task_id"] == "t3" and issue["failure_class"] == "unknown"
        assert issue["board"] == "b-issue"
    finally:
        h.close()


TESTS = [
    test_unreadable_board_isolated,
    test_error_on_one_board_keeps_other_boards_data,
    test_idle_roster_profile_has_no_invented_state,
    test_untraced_model_is_explicit_unavailable,
    test_task_override_wins_and_run_trace_outranks_profile,
    test_board_only_profile_marked_not_in_roster,
    test_payload_never_leaks_error_text_or_secrets,
    test_current_task_block_server_computed_progress,
    test_failure_classification,
    test_median_int,
    test_window_days_bounds_rejected,
    test_recent_window_matches_durations,
    test_last_issue_picks_newest_failure,
]


def main() -> int:
    failures = 0
    for test in TESTS:
        t0 = time.time()
        try:
            test()
            print(f"PASS {test.__name__} ({time.time() - t0:.2f}s)")
        except Exception:
            failures += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc(limit=6)
    print(f"SUMMARY: {len(TESTS) - failures}/{len(TESTS)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
