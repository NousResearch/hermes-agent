"""Targeted backend tests for the v1.3 ``GET /hist`` + ``GET /hist/profiles``
endpoints (M4-HIST).

Run: ``python test_plugin_api_hist.py`` from this directory (stdlib only, same
convention as ``test_plugin_api_bots.py``). Everything runs against TEMP board
databases (``kb.list_boards`` / ``kbc.connect_closing`` patched and restored);
the real boards are never opened and never written. The clock is injected
(``plugin_api._hist_now``) so every window expectation is deterministic.

Covers the M4-HIST acceptance criteria:
- explicit windows (24h/7d/30d), bucket plan + 168-point cap, 422/400 bounds;
- total/median/p90/p95 worked time, in-flight exclusion, invalid durations;
- failure-cause ranking with shares and a last example (task id/date/duration,
  no free text), EOF→Crashed through the server-side classifier;
- profile scope, and a profile with no history (honest zeros, not a fabrication);
- bounded time series with zero-filled buckets and exact sums;
- top longest / repeated tasks with ``top_n``;
- heartbeat staleness from the canonical columns, the 'heartbeat' event
  fallback, and "unknown" when neither exists (never invented);
- repeated-timeout and median-vs-cap signals, absent cap → absent ratio;
- board error isolation, row-cap skip (never partial), read-deadline skip;
- global == sum of per-board, mirrored-board detection, profile-scoped per_board;
- comments counted but bodies never read; task types from structured columns only;
- no error/summary/metadata/body text, no secrets, no tool arguments, bounded strings.
"""

from __future__ import annotations

import json
import tempfile
import traceback
from pathlib import Path

import plugin_api
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

FIXED_NOW = 1_800_000_000  # frozen clock, injected into the endpoint
FORBIDDEN_KEYS = ("error", "summary", "metadata", "body", "claim_lock",
                  "worker_pid", "log", "args", "stack")


# --------------------------------------------------------------------------
# Isolated board/clock harness (temp DBs, patched module attrs, restored)
# --------------------------------------------------------------------------

class HistHarness:
    """Installs fake boards + a frozen clock around one /hist call."""

    def __init__(self, boards):
        self._board_map = {slug: db_path for slug, db_path in boards}
        self._real_list_boards = kb.list_boards
        self._real_connect_closing = kbc.connect_closing
        self._real_now = plugin_api._hist_now
        kb.list_boards = lambda include_archived=False: [
            {"slug": s} for s in sorted(self._board_map, key=str.lower)]

        def fake_connect_closing(db_path=None, *, board=None):
            target = self._board_map.get(board)
            if target is not None:
                return self._real_connect_closing(db_path=target)
            raise RuntimeError(f"simulated unreadable board {board!r}")

        kbc.connect_closing = fake_connect_closing
        plugin_api._hist_now = lambda: FIXED_NOW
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
            f"{path} {params}: {resp.status_code} {resp.text[:300]}"
        return resp.json()

    def close(self):
        kb.list_boards = self._real_list_boards
        kbc.connect_closing = self._real_connect_closing
        plugin_api._hist_now = self._real_now


def hist_board(slug, *, tasks=(), runs=(), comments=(), events=()):
    """Create an isolated board DB; return its path."""
    root = Path(tempfile.mkdtemp(prefix=f"mc_hist_{slug}_"))
    db_path = kbc.init_db(root / f"{slug}.db")
    with kbc.connect_closing(db_path=db_path) as conn:
        for t in tasks:
            conn.execute(
                "INSERT INTO tasks (id, title, body, assignee, status, priority,"
                " created_at, started_at, completed_at, max_runtime_seconds,"
                " last_heartbeat_at, current_run_id, workflow_template_id,"
                " skills, project_id, model_override, provider_override)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (t["id"], t.get("title", ""), t.get("body", ""),
                 t.get("assignee", "alpha"), t.get("status", "done"),
                 t.get("priority", 3), t.get("created_at", FIXED_NOW - 86400),
                 t.get("started_at"), t.get("completed_at"),
                 t.get("max_runtime_seconds"), t.get("last_heartbeat_at"),
                 t.get("current_run_id"), t.get("workflow_template_id"),
                 t.get("skills"), t.get("project_id"), t.get("model_override"),
                 t.get("provider_override")))
        for r in runs:
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome,"
                " started_at, ended_at, error, max_runtime_seconds,"
                " last_heartbeat_at, metadata)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (r["task_id"], r.get("profile", "alpha"),
                 r.get("status", "running" if r.get("ended_at") is None else "done"),
                 r.get("outcome"), r["started_at"], r.get("ended_at"),
                 r.get("error"), r.get("max_runtime_seconds"),
                 r.get("last_heartbeat_at"), r.get("metadata", "{}")))
        for c in comments:
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at)"
                " VALUES (?,?,?,?)",
                (c["task_id"], c.get("author", "tester"), c.get("body", ""),
                 c["created_at"]))
        for e in events:
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at)"
                " VALUES (?,?,?,?)",
                (e["task_id"], e["kind"], e.get("payload"), e["created_at"]))
        conn.commit()
    return db_path


def task(tid, **kwargs):
    base = {"id": tid, "title": f"task {tid}", "assignee": "alpha",
            "status": "done", "created_at": FIXED_NOW - 86400}
    base.update(kwargs)
    return base


def run(tid, profile, outcome, started_at, ended_at=None, **kwargs):
    row = {"task_id": tid, "profile": profile, "outcome": outcome,
           "started_at": started_at, "ended_at": ended_at}
    row.update(kwargs)
    return row


# --------------------------------------------------------------------------
# Windows, bucket plan, bounds
# --------------------------------------------------------------------------

def test_hist_windows_bucket_plan_and_bounds():
    db = hist_board("b", tasks=[task("t1")],
                    runs=[run("t1", "alpha", "completed", FIXED_NOW - 100,
                             FIXED_NOW - 40)])
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "24h"})
        assert d["window"] == "24h" and d["window_seconds"] == 86400
        assert d["bucket"] == "hour"
        assert len(d["time_series"]["points"]) == 24
        assert d["time_series"]["bucket_seconds"] == 3600
        assert d["window_end"] - d["window_start"] == 86400
        assert d["window_end"] >= FIXED_NOW          # never drops recent runs
        assert d["generated_at_epoch"] == FIXED_NOW
        assert d["timezone"] and isinstance(d["utc_offset_seconds"], int)
        # 7d: hourly (168) or daily (7); 30d: daily (30)
        assert len(h.json("/hist", {"window": "7d", "bucket": "hour"})
                   ["time_series"]["points"]) == 168
        assert len(h.json("/hist", {"window": "7d", "bucket": "day"})
                   ["time_series"]["points"]) == 7
        assert len(h.json("/hist", {"window": "30d", "bucket": "day"})
                   ["time_series"]["points"]) == 30
        # rejected combinations
        assert h.get("/hist", {"window": "30d", "bucket": "hour"}).status_code == 422
        assert h.get("/hist", {"window": "24h", "bucket": "day"}).status_code == 422
        assert h.get("/hist", {"window": "7d", "top_n": 0}).status_code == 422
        assert h.get("/hist", {"window": "7d", "top_n": 21}).status_code == 422
        assert h.get("/hist", {"window": "9d"}).status_code == 422
        assert h.get("/hist", {"bucket": "week"}).status_code == 422
        assert h.get("/hist", {"window": "7d", "scope": "profile"}).status_code == 400
    finally:
        h.close()


def test_hist_scope_profile_requires_profile_and_echoes_window():
    db = hist_board("b", tasks=[task("t1")],
                    runs=[run("t1", "alpha", "completed", FIXED_NOW - 100,
                             FIXED_NOW - 40)])
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "24h", "scope": "profile",
                            "profile": "alpha"})
        assert d["scope"] == "profile" and d["profile"] == "alpha"
        assert d["window"] == "24h" and d["window_seconds"] == 86400
        assert d["totals"]["runs"] == 1
        assert d["scope"] != "global"
    finally:
        h.close()


# --------------------------------------------------------------------------
# Durations / percentiles
# --------------------------------------------------------------------------

def test_hist_durations_median_percentiles_and_invalid():
    runs = [
        run("t1", "alpha", "completed", FIXED_NOW - 4000, FIXED_NOW - 3900),  # 100
        run("t2", "alpha", "completed", FIXED_NOW - 3000, FIXED_NOW - 2800),  # 200
        run("t3", "alpha", "completed", FIXED_NOW - 2000, FIXED_NOW - 1700),  # 300
        run("t4", "alpha", "completed", FIXED_NOW - 1000, FIXED_NOW - 600),   # 400
        run("t5", "alpha", "completed", FIXED_NOW - 500, FIXED_NOW - 600),    # ended < started
        run("t6", "alpha", "completed", FIXED_NOW - 100, None),                # in flight
    ]
    db = hist_board("b", tasks=[task(f"t{i}") for i in range(1, 7)], runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "30d", "bucket": "day"})
        totals = d["totals"]
        assert totals["runs"] == 6
        assert totals["closed_runs"] == 5
        assert totals["running_runs"] == 1
        assert totals["worked_seconds_total"] == 1000      # in-flight excluded
        assert totals["worked_seconds_median"] == 250       # (200+300)//2
        assert totals["invalid_durations"] == 1
        assert totals["worked_seconds_mean"] == 250.0
        assert totals["worked_seconds_p90"] == \
            plugin_api._hist_percentile([100, 200, 300, 400], 0.90)
        assert totals["worked_seconds_p95"] == \
            plugin_api._hist_percentile([100, 200, 300, 400], 0.95)
        # the in-flight run is not a duration and not a failure
        assert "completed" in d["outcome_counts"]
        assert d["failure_causes"] == []
    finally:
        h.close()


def test_hist_percentile_helper():
    assert plugin_api._hist_percentile([], 0.9) is None
    assert plugin_api._hist_percentile([42], 0.9) == 42.0
    assert plugin_api._hist_percentile([100, 200, 300, 400], 0.5) == 250.0
    assert plugin_api._hist_percentile([100, 200, 300, 400], 0.9) == 370.0
    assert plugin_api._hist_percentile([1, 2, 3, 4], 1.0) == 4.0


# --------------------------------------------------------------------------
# Failure causes / ranking / last example
# --------------------------------------------------------------------------

def test_hist_failure_cause_ranking_and_last_example():
    t = FIXED_NOW
    runs = [
        run("t1", "alpha", "timed_out", t - 1000, t - 500),
        run("t2", "alpha", "timed_out", t - 2000, t - 1000),
        run("t3", "alpha", "gave_up", t - 3000, t - 2000),
        run("t4", "alpha", "rate_limited", t - 4000, t - 3000,
            error="429 quota exceeded for key"),
        run("t5", "alpha", "crashed", t - 5000, t - 4000, error="EOF read crash"),
        run("t6", "alpha", "blocked", t - 6000, t - 5000),
        # no structured outcome, EOF text ⇒ unknown + EOF ⇒ crashed
        run("t7", "alpha", None, t - 7000, t - 6000, error="EOF: pipe closed"),
        run("t8", "alpha", "completed", t - 8000, t - 7500),
        run("t9", "alpha", "review_requested", t - 9000, t - 8500),
        run("t10", "alpha", "changes_requested", t - 10000, t - 9500),
    ]
    db = hist_board("b", tasks=[task(f"t{i}") for i in range(1, 11)], runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        causes = {c["cause"]: c for c in d["failure_causes"]}
        assert set(causes) == {"wall_clock_timeout", "rate_limited_quota",
                              "crashed", "blocked"}
        assert causes["wall_clock_timeout"]["count"] == 2
        assert causes["rate_limited_quota"]["count"] == 1
        # gave_up (breaker trip) counts as crashed, like the structured crash and the EOF death
        assert causes["crashed"]["count"] == 3
        assert causes["blocked"]["count"] == 1       # blocked_manual → blocked
        counts = [c["count"] for c in d["failure_causes"]]
        assert counts == sorted(counts, reverse=True)
        assert abs(sum(c["failure_share"] for c in d["failure_causes"]) - 1.0) < 1e-3
        # 7 failures / 10 closed runs
        assert abs(sum(c["share"] for c in d["failure_causes"]) - 0.7) < 1e-3
        assert d["totals"]["failure_rate"] == 0.7
        assert d["totals"]["success_rate"] == 0.1
        # hand-offs are not failures and not causes
        assert d["outcome_counts"]["review_requested"] == 1
        assert d["outcome_counts"]["changes_requested"] == 1
        assert "review_requested" not in causes
        # last example: whitelisted fields only, no free text
        for cause in d["failure_causes"]:
            last = cause["last"]
            assert {"task_id", "board", "profile", "outcome", "ended_at",
                    "ended_at_iso", "duration_s"} <= set(last)
            assert "error" not in last and "summary" not in last
            assert isinstance(last["duration_s"], int)
        assert causes["crashed"]["last"]["task_id"] == "t3"   # gave_up, most recent crashed-class run
        assert causes["crashed"]["last"]["duration_s"] == 1000
        assert causes["wall_clock_timeout"]["last"]["task_id"] == "t1"
        # the taxonomy is explicit, including zero-count causes
        assert set(plugin_api._HIST_CAUSES) >= set(causes)
        assert "provider_degraded" in d["cause_taxonomy"]
    finally:
        h.close()


# --------------------------------------------------------------------------
# Profile scope + empty profile
# --------------------------------------------------------------------------

def test_hist_profile_scope_and_profile_without_history():
    t = FIXED_NOW
    db = hist_board(
        "b",
        tasks=[task("a1"), task("a2"), task("a3"), task("b1")],
        runs=[run("a1", "alpha", "completed", t - 1000, t - 900),
              run("a2", "alpha", "completed", t - 2000, t - 1500),
              run("a3", "alpha", "timed_out", t - 3000, t - 2000),
              run("b1", "beta", "completed", t - 4000, t - 3000)])
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day",
                            "scope": "profile", "profile": "alpha"})
        assert d["totals"]["runs"] == 3
        assert d["totals"]["closed_runs"] == 3
        assert d["totals"]["success_rate"] == round(2 / 3, 4)
        assert d["totals"]["failure_rate"] == 0.3333
        # per_board is scoped to alpha, not the global total
        assert all(board["runs"] == 3 for board in d["data_quality"]["per_board"])
        assert d["data_quality"]["profiles_in_window"] == 2

        empty = h.json("/hist", {"window": "24h", "bucket": "hour",
                                "scope": "profile", "profile": "nobody"})
        assert empty["totals"]["runs"] == 0
        assert empty["totals"]["closed_runs"] == 0
        assert empty["totals"]["worked_seconds_median"] is None
        assert empty["totals"]["success_rate"] is None
        assert empty["failure_causes"] == []
        assert empty["top"] == {"longest_tasks": [], "repeated_tasks": []}
        assert len(empty["time_series"]["points"]) == 24
        assert all(point["runs"] == 0 for point in empty["time_series"]["points"])

        table = h.json("/hist/profiles", {"window": "7d", "bucket": "day"})
        names = {entry["profile"] for entry in table["profiles"]}
        assert {"alpha", "beta"} <= names
        assert all(entry["runs"] > 0 for entry in table["profiles"])
        by_name = {entry["profile"]: entry for entry in table["profiles"]}
        assert by_name["alpha"]["runs"] == 3
        assert by_name["beta"]["runs"] == 1
        assert by_name["alpha"]["worked_seconds_median"] == 500
    finally:
        h.close()


# --------------------------------------------------------------------------
# Time series
# --------------------------------------------------------------------------

def test_hist_time_series_zero_filled_and_sums():
    t = FIXED_NOW
    base = t - 3 * 3600
    runs = [run(f"t{i}", "alpha", "completed" if i % 2 else "timed_out",
                base - i * 3600, base - i * 3600 + 60) for i in range(6)]
    db = hist_board("b", tasks=[task(f"t{i}") for i in range(6)], runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "hour"})
        points = d["time_series"]["points"]
        assert len(points) == 168
        assert points[0]["bucket_start"] == d["window_start"]
        assert points[-1]["bucket_start"] + 3600 == d["window_end"]
        offset = d["utc_offset_seconds"]
        assert all((p["bucket_start"] + offset) % 3600 == 0 for p in points)
        assert sum(p["runs"] for p in points) == d["totals"]["runs"]
        assert sum(p["failures"] for p in points) == \
            sum(c["count"] for c in d["failure_causes"])
        assert sum(p["worked_seconds"] for p in points) == \
            d["totals"]["worked_seconds_total"]
        assert any(p["runs"] == 0 for p in points)   # zero-filled
        # the 6 runs land in 6 distinct buckets
        assert sum(1 for p in points if p["runs"] == 1) == 6
    finally:
        h.close()


# --------------------------------------------------------------------------
# Top tasks
# --------------------------------------------------------------------------

def test_hist_top_longest_and_repeated():
    t = FIXED_NOW
    # tA: 3 runs x 300 = 900; tB: 1 run 800; tC: 2 runs 100 + 50
    runs = [
        run("tA", "alpha", "completed", t - 30000, t - 29700),
        run("tA", "alpha", "completed", t - 20000, t - 19700),
        run("tA", "alpha", "completed", t - 10000, t - 9700),
        run("tB", "alpha", "completed", t - 25000, t - 24200),
        run("tC", "alpha", "completed", t - 5000, t - 4900),
        run("tC", "alpha", "completed", t - 4000, t - 3950),
    ]
    db = hist_board("b", tasks=[task("tA"), task("tB"), task("tC")], runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day", "top_n": 2})
        longest = d["top"]["longest_tasks"]
        assert len(longest) == 2
        assert longest[0]["task_id"] == "tA"
        assert longest[0]["runs"] == 3
        assert longest[0]["total_worked_seconds"] == 900
        assert [row["task_id"] for row in longest[1:]] == ["tB"]
        repeated = d["top"]["repeated_tasks"]
        assert [row["task_id"] for row in repeated] == ["tA", "tC"]
        assert all(row["runs"] > 1 for row in repeated)
        assert all("title" in row and len(row["title"]) <= 140 for row in longest)
        # top_n is honoured for the longest list too
        d3 = h.json("/hist", {"window": "7d", "bucket": "day", "top_n": 1})
        assert len(d3["top"]["longest_tasks"]) == 1
    finally:
        h.close()


# --------------------------------------------------------------------------
# No free text / secrets
# --------------------------------------------------------------------------

def test_hist_payload_has_no_free_text_or_secrets():
    secret = ("sk-abcdef123 SHOULD_NOT_LEAK base_url=http://internal "
              "toolarg rm -rf /")
    db = hist_board(
        "b",
        tasks=[task("t1", title="X" * 300, body="BODY_MARKER " + secret),
               task("t2", title="normal task")],
        runs=[run("t1", "alpha", "completed", FIXED_NOW - 1000, FIXED_NOW - 900,
                  metadata='{"worker_output": "LOG_MARKER " + "sk-abcdef123"}'),
              run("t2", "alpha", "crashed", FIXED_NOW - 2000, FIXED_NOW - 1000,
                  error=secret)],
        events=[{"task_id": "t1", "kind": "commented",
                 "payload": json.dumps({"secret": "EVENT_MARKER"}),
                 "created_at": FIXED_NOW - 950}],
    )
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        blob = json.dumps(d)
        for needle in ("SHOULD_NOT_LEAK", "sk-abcdef123", "base_url", "rm -rf",
                       "toolarg", "BODY_MARKER", "LOG_MARKER", "EVENT_MARKER",
                       "EVENT_MARKER"):
            assert needle not in blob, f"leaked {needle!r}"

        def walk(value, path="", in_quality=False):
            if isinstance(value, dict):
                for key, child in value.items():
                    assert key not in FORBIDDEN_KEYS, f"key {key} at {path}"
                    walk(child, f"{path}/{key}",
                         in_quality or key == "data_quality")
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    walk(child, f"{path}/{index}", in_quality)
            elif isinstance(value, str):
                # Prose inside data_quality is explanatory metadata (still
                # bounded and sanitised); every data string is capped at 200.
                if not in_quality:
                    assert len(value) <= 200, f"unbounded string at {path}: {value[:60]!r}"

        walk(d)
        # titles are bounded (140) even when the stored title is 300 chars
        titles = [row["title"] for row in d["top"]["longest_tasks"] if row["title"]]
        assert all(len(title) <= 140 for title in titles)
        # the long title was truncated, not forwarded whole
        assert all(len(title) < 300 for title in titles)
    finally:
        h.close()


# --------------------------------------------------------------------------
# Heartbeat signals
# --------------------------------------------------------------------------

def test_hist_heartbeat_stale_event_fallback_and_unknown():
    now = FIXED_NOW
    db = hist_board(
        "b",
        tasks=[task("t_stale", status="running", last_heartbeat_at=now - 7200),
               task("t_fresh", status="running", last_heartbeat_at=now - 60),
               task("t_unknown", status="running"),
               task("t_event", status="running")],
        runs=[run("t_stale", "alpha", "running", now - 20000, None,
                  last_heartbeat_at=now - 7200, max_runtime_seconds=3600),
              run("t_fresh", "alpha", "running", now - 1000, None,
                  last_heartbeat_at=now - 60, max_runtime_seconds=3600),
              run("t_unknown", "alpha", "running", now - 5000, None,
                  max_runtime_seconds=3600),
              run("t_event", "alpha", "running", now - 1000, None,
                  max_runtime_seconds=3600)],
        events=[{"task_id": "t_event", "kind": "heartbeat",
                 "created_at": now - 7200}],
    )
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "24h", "bucket": "hour"})
        heartbeat = d["optimization_signals"]["heartbeat_stale"]
        assert heartbeat["stale_after_s"] == 3600
        assert heartbeat["scope"] == "current_runs_in_window"
        items = {row["task_id"]: row for row in heartbeat["items"]}
        assert "t_stale" in items
        assert items["t_stale"]["heartbeat_age_s"] > 7000
        assert items["t_stale"]["heartbeat_source"] == "task_runs.last_heartbeat_at"
        assert "t_fresh" not in items          # recent heartbeat, not stale
        # no columns → kernel 'heartbeat' event timestamp is used as fallback
        assert "t_event" in items
        assert items["t_event"]["heartbeat_source"] == "task_events:heartbeat"
        assert items["t_event"]["heartbeat_age_s"] > 7000
        # neither columns nor event ⇒ unknown, never invented as fresh/stale
        assert "t_unknown" not in items
        assert heartbeat["unknown_heartbeat"] >= 1
    finally:
        h.close()


# --------------------------------------------------------------------------
# Optimisation signals
# --------------------------------------------------------------------------

def test_hist_repeated_timeouts_and_median_vs_cap():
    t = FIXED_NOW
    runs = [
        run("t1", "alpha", "timed_out", t - 10000, t - 9400, max_runtime_seconds=600),
        run("t2", "alpha", "timed_out", t - 20000, t - 19400, max_runtime_seconds=600),
        run("t3", "alpha", "completed", t - 30000, t - 29700, max_runtime_seconds=600),
        run("t4", "alpha", "completed", t - 40000, t - 39700, max_runtime_seconds=600),
    ]
    db = hist_board("b", tasks=[task(f"t{i}") for i in range(1, 5)], runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "30d", "bucket": "day"})
        signals = d["optimization_signals"]
        entries = [row for row in signals["repeated_timeouts"]
                   if row["profile"] == "alpha"]
        assert len(entries) == 1
        entry = entries[0]
        assert entry["timeouts"] == 2
        assert entry["repeated"] is True
        assert entry["closed_runs"] == 4
        assert entry["timeout_rate"] == 0.5
        cap_entries = [row for row in signals["median_vs_cap"]
                       if row["profile"] == "alpha"]
        assert len(cap_entries) == 1
        cap = cap_entries[0]
        assert cap["cap_seconds"] == 600
        assert cap["median_seconds"] == 450          # median of 600,600,300,300
        assert cap["headroom_ratio"] == 0.75
        assert cap["cap_sources"] == ["run.max_runtime_seconds"]
        assert cap["runs_with_cap"] == 4
        # a profile/model without any cap is absent from median_vs_cap (no fake ratio)
        assert all(row["cap_seconds"] for row in signals["median_vs_cap"])
    finally:
        h.close()


# --------------------------------------------------------------------------
# Board isolation / caps / deadline
# --------------------------------------------------------------------------

def test_hist_row_cap_skips_board_without_partial_count():
    good_db = hist_board(
        "b-good", tasks=[task("t1"), task("t2"), task("t3")],
        runs=[run("t1", "alpha", "completed", FIXED_NOW - 1000, FIXED_NOW - 900),
              run("t2", "alpha", "completed", FIXED_NOW - 1100, FIXED_NOW - 1000),
              run("t3", "alpha", "completed", FIXED_NOW - 1200, FIXED_NOW - 1100)])
    big_db = hist_board(
        "b-big", tasks=[task(f"s{i}") for i in range(6)],
        runs=[run(f"s{i}", "alpha", "completed", FIXED_NOW - 1000 - i * 100,
                  FIXED_NOW - 900 - i * 100) for i in range(6)])
    old_cap = plugin_api._HIST_MAX_RUNS_PER_BOARD
    plugin_api._HIST_MAX_RUNS_PER_BOARD = 5
    h = HistHarness([("b-big", big_db), ("b-good", good_db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        assert "b-big" in [entry["slug"] for entry in d["data_quality"]["boards_skipped"]]
        # not partially counted: only b-good's 3 runs
        assert d["totals"]["runs"] == 3
        assert d["totals"]["closed_runs"] == 3
        assert d["data_quality"]["runs_read"] == 3
    finally:
        plugin_api._HIST_MAX_RUNS_PER_BOARD = old_cap
        h.close()


def test_hist_board_error_isolated_and_deadline_skip():
    good_db = hist_board("b-good", tasks=[task("t1")],
                        runs=[run("t1", "alpha", "completed",
                                 FIXED_NOW - 100, FIXED_NOW - 50)])
    h = HistHarness([("b-good", good_db), ("b-bad", None)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        assert [entry["slug"] for entry in d["data_quality"]["boards_skipped"]] == ["b-bad"]
        assert d["totals"]["runs"] == 1

        old_deadline = plugin_api._HIST_READ_DEADLINE_S
        plugin_api._HIST_READ_DEADLINE_S = 0
        try:
            d2 = h.json("/hist", {"window": "7d", "bucket": "day"})
            assert d2["totals"]["runs"] == 0
            assert len(d2["data_quality"]["boards_skipped"]) == 2
            assert len(d2["time_series"]["points"]) == 7
        finally:
            plugin_api._HIST_READ_DEADLINE_S = old_deadline
    finally:
        h.close()


# --------------------------------------------------------------------------
# Global == sum of per-board, mirrored boards, comments, task types
# --------------------------------------------------------------------------

def test_hist_global_equals_sum_of_boards_and_mirror_flag():
    runs = [run("t1", "alpha", "completed", FIXED_NOW - 1000, FIXED_NOW - 900),
            run("t2", "beta", "timed_out", FIXED_NOW - 2000, FIXED_NOW - 1500)]
    tasks = [task("t1"), task("t2")]
    db1 = hist_board("b1", tasks=tasks, runs=runs)
    db2 = hist_board("b2", tasks=tasks, runs=runs)
    h = HistHarness([("b1", db1), ("b2", db2)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        assert d["data_quality"]["duplicate_content"] is True
        assert d["data_quality"]["duplicate_note"] and "2 boards" in d["data_quality"]["duplicate_note"]
        assert d["totals"]["runs"] == 4      # 2 per mirrored board
        assert d["totals"]["closed_runs"] == 4
        per_board = d["data_quality"]["per_board"]
        assert sum(board["runs"] for board in per_board) == d["totals"]["runs"]
        assert sum(board["worked_seconds_total"] for board in per_board) == \
            d["totals"]["worked_seconds_total"]
        # profile-scoped per_board is filtered to the profile
        scoped = h.json("/hist", {"window": "7d", "bucket": "day",
                                "scope": "profile", "profile": "alpha"})
        assert scoped["totals"]["runs"] == 2
        assert all(board["runs"] == 1 for board in scoped["data_quality"]["per_board"])
        # comments per board are counted, bodies never read
        assert d["totals"]["comments_count"] == 0
    finally:
        h.close()


def test_hist_comments_counted_without_bodies():
    db = hist_board(
        "b", tasks=[task("t1")],
        runs=[run("t1", "alpha", "completed", FIXED_NOW - 1000, FIXED_NOW - 900)],
        comments=[{"task_id": "t1", "body": "SECRET_BODY_MARKER",
                   "created_at": FIXED_NOW - 950},
                  {"task_id": "t1", "body": "second comment",
                   "created_at": FIXED_NOW - 800}])
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        assert d["totals"]["comments_count"] == 2
        assert "SECRET_BODY_MARKER" not in json.dumps(d)
        assert d["data_quality"]["comments_complete"] is True
    finally:
        h.close()


def test_hist_task_type_uses_structured_columns_only():
    import json as _json
    t = FIXED_NOW
    tasks = [
        task("t1", skills=_json.dumps(["alpha-skill"])),
        task("t2", workflow_template_id="tpl-review"),
        task("t3", title="totally different words"),   # no structured type
        task("t4", project_id="proj-1"),
    ]
    runs = [run(f"t{i}", "alpha", "completed", t - 1000 - i * 100,
                t - 900 - i * 100) for i in range(1, 5)]
    db = hist_board("b", tasks=tasks, runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        types = d["avg_duration_by_task_type"]
        assert "skills:alpha-skill" in types
        assert "template:tpl-review" in types
        assert "project:proj-1" in types
        assert "unclassified" in types
        assert not any("totally different" in key for key in types)
        assert types["unclassified"]["runs"] == 1
        assert types["skills:alpha-skill"]["runs"] == 1
    finally:
        h.close()


def test_hist_long_duration_invalid_and_excluded():
    t = FIXED_NOW
    MAX = 30 * 86400
    runs = [
        # recent start, corrupt future end -> 40d, over the cap
        run("long40", "alpha", "completed", t - 1000, t - 1000 + 40 * 86400),
        # 30d + 200s, over the cap
        run("over30", "alpha", "completed", t - 2000, t - 2000 + MAX + 200),
        # exactly 30d, valid boundary
        run("edge30", "alpha", "completed", t - 3000, t - 3000 + MAX),
        run("ok1", "alpha", "completed", t - 4000, t - 3900),   # 100s
        run("ok2", "alpha", "completed", t - 5000, t - 4800),   # 200s
    ]
    db = hist_board("b",
                    tasks=[task(x) for x in ("long40", "over30", "edge30", "ok1", "ok2")],
                    runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "30d", "bucket": "day"})
        totals = d["totals"]
        assert totals["runs"] == 5
        assert totals["closed_runs"] == 5
        # the two >30d runs are invalid durations but still closed/completed
        assert totals["invalid_durations"] == 2
        assert totals["worked_seconds_total"] == 100 + 200 + MAX
        assert totals["worked_seconds_median"] == 200
        assert d["outcome_counts"]["completed"] == 5
        # /hist/profiles uses the same accumulator and must exclude them too
        table = h.json("/hist/profiles", {"window": "30d", "bucket": "day"})
        alpha = next(p for p in table["profiles"] if p["profile"] == "alpha")
        assert alpha["worked_seconds_total"] == 100 + 200 + MAX
        assert alpha["worked_seconds_median"] == 200
        # the 30d boundary is kept; the 40d/over-cap runs contribute no duration
        longest = {row["task_id"]: row for row in d["top"]["longest_tasks"]}
        assert longest["edge30"]["total_worked_seconds"] == MAX
        assert longest["long40"]["total_worked_seconds"] == 0
        assert longest["over30"]["total_worked_seconds"] == 0
    finally:
        h.close()


def test_hist_running_attempts_counted_in_task_type_not_durations():
    t = FIXED_NOW
    runs = [
        run("rep", "alpha", "completed", t - 20000, t - 19900),  # 100s closed
        run("rep", "alpha", "running", t - 1000, None),           # running attempt
        run("one", "alpha", "completed", t - 30000, t - 29900),   # 100s closed
    ]
    db = hist_board("b", tasks=[task("rep"), task("one")], runs=runs)
    h = HistHarness([("b", db)])
    try:
        d = h.json("/hist", {"window": "7d", "bucket": "day"})
        totals = d["totals"]
        assert totals["runs"] == 3
        assert totals["closed_runs"] == 2
        assert totals["running_runs"] == 1
        assert totals["worked_seconds_total"] == 200
        rep = next(row for row in d["top"]["longest_tasks"] if row["task_id"] == "rep")
        assert rep["runs"] == 2
        assert rep["outcomes"] == {"completed": 1, "running": 1}
        assert rep["total_worked_seconds"] == 100
        assert any(row["task_id"] == "rep" for row in d["top"]["repeated_tasks"])
        # type counters include the attempt, durations stay closed-only
        types = d["avg_duration_by_task_type"]
        assert types["unclassified"]["runs"] == 3
        assert types["unclassified"]["worked_seconds_total"] == 200
        assert types["unclassified"]["outcomes"].get("running") == 1
        # global outcome_counts stays closed-only
        assert "running" not in d["outcome_counts"]
        assert sum(d["outcome_counts"].values()) == totals["closed_runs"]
        # profiles table sees the attempt but only closed durations
        table = h.json("/hist/profiles", {"window": "7d", "bucket": "day"})
        alpha = next(p for p in table["profiles"] if p["profile"] == "alpha")
        assert alpha["runs"] == 3
        assert alpha["closed_runs"] == 2
        assert alpha["running_runs"] == 1
        assert alpha["worked_seconds_total"] == 200
        assert alpha["worked_seconds_median"] == 100
    finally:
        h.close()


TESTS = [
    test_hist_windows_bucket_plan_and_bounds,
    test_hist_scope_profile_requires_profile_and_echoes_window,
    test_hist_durations_median_percentiles_and_invalid,
    test_hist_long_duration_invalid_and_excluded,
    test_hist_running_attempts_counted_in_task_type_not_durations,
    test_hist_percentile_helper,
    test_hist_failure_cause_ranking_and_last_example,
    test_hist_profile_scope_and_profile_without_history,
    test_hist_time_series_zero_filled_and_sums,
    test_hist_top_longest_and_repeated,
    test_hist_payload_has_no_free_text_or_secrets,
    test_hist_heartbeat_stale_event_fallback_and_unknown,
    test_hist_repeated_timeouts_and_median_vs_cap,
    test_hist_row_cap_skips_board_without_partial_count,
    test_hist_board_error_isolated_and_deadline_skip,
    test_hist_global_equals_sum_of_boards_and_mirror_flag,
    test_hist_comments_counted_without_bodies,
    test_hist_task_type_uses_structured_columns_only,
]


def main() -> int:
    failures = 0
    for test in TESTS:
        t0 = __import__("time").time()
        try:
            test()
            print(f"PASS {test.__name__} ({__import__('time').time() - t0:.2f}s)")
        except Exception:
            failures += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc(limit=8)
    print(f"SUMMARY: {len(TESTS) - failures}/{len(TESTS)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())