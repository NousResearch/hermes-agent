"""The timing report records a job's runner-queue time apart from its execution time.

The jobs API creates a job (``created_at``) once its ``needs:`` finish and ``started_at`` is when a
runner picked it up. Queue time mostly measures runner capacity, not the PR, so the report splits it
out of each job and out of the run's wall time, and judges wall-time regressions without it.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser

from scripts.ci import timings_report

_T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _ts(seconds: float) -> str:
    return (_T0 + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def _raw(name: str, created: float, started: float, completed: float, conclusion: str = "success",
         **extra) -> dict:
    return {"name": name, "status": "completed", "conclusion": conclusion, "created_at": _ts(created),
            "started_at": _ts(started), "completed_at": _ts(completed), "steps": [],
            "runner_name": "runner", **extra}


def _timings(*raw: dict) -> dict:
    return {"run_id": "1", "head_sha": "abc", "created_at": "",
            "jobs": [timings_report._normalize_job(job) for job in raw]}


def _pipeline(slow_lane_queue: float = 0, fast_lane_run: float = 77, detect_queue: float = 5) -> dict:
    """detect → two parallel lanes → gate; the slow lane waits ``slow_lane_queue`` for a runner."""
    d = detect_queue
    lanes_ready = d + 16
    slow_end = lanes_ready + slow_lane_queue + 200
    fast_end = lanes_ready + 2 + fast_lane_run
    gate = max(slow_end, fast_end) + 1
    return _timings(
        _raw("detect", 0, d, d + 15),
        _raw("fast lane", lanes_ready, lanes_ready + 2, fast_end),
        _raw("slow lane", lanes_ready, lanes_ready + slow_lane_queue, slow_end),
        _raw("gate", gate, gate + 4, gate + 14),
        _raw("skipped lane", lanes_ready, lanes_ready, lanes_ready, conclusion="skipped"),
    )


def _verdict(current: dict, baseline: dict | None) -> dict:
    return timings_report.generate_review_status(current, baseline)[0]["results"][0]


def test_each_job_records_queue_apart_from_execution():
    jobs = {job["name"]: job for job in _pipeline(slow_lane_queue=60)["jobs"]}
    assert jobs["slow lane"]["queue_s"] == 60
    assert jobs["slow lane"]["duration_s"] == 200


def test_wall_time_splits_along_the_critical_path():
    stats = timings_report.compute_stats(_pipeline(slow_lane_queue=60))
    # detect (5 queued + 15 run) → 1s dispatch → slow lane (60 + 200) → 1s → gate (4 + 10).
    assert stats["wall"] == 296, "wall runs from the first job's creation to the last completion"
    assert stats["wall_execution"] == 225
    assert stats["wall_queue"] == 69, "the fast lane's queue is off the critical path"
    assert stats["wall_between"] == 2
    assert stats["wall_without_queue"] == 227
    assert stats["total_queue"] == 5 + 2 + 60 + 4


def test_a_queue_only_slowdown_is_not_a_regression_warning():
    current, baseline = _pipeline(slow_lane_queue=300), _pipeline()
    stats = timings_report.compute_stats(current, baseline)
    assert stats["wall"] > 2 * stats["bl_wall"]
    assert stats["wall_without_queue"] == stats["bl_wall_without_queue"]
    result = _verdict(current, baseline)
    assert result["kind"] == "debug"
    assert "queue" in result["summary"] and "execution" in result["summary"]


def test_an_execution_slowdown_still_warns():
    current = _pipeline()
    slow = current["jobs"][2]
    slow.update(completed_at=_ts(21 + 400), duration_s=400)
    current["jobs"][3].update(created_at=_ts(422), started_at=_ts(426), completed_at=_ts(436))
    assert _verdict(current, _pipeline())["kind"] == "warning"


def test_a_slower_lane_hidden_behind_another_lanes_queue_still_warns():
    """The fast lane regresses while the slow lane's queue moves the critical path onto the slow
    lane: critical-path execution drops, but wall time without queue still grows."""
    baseline = _pipeline(fast_lane_run=300)
    current = _pipeline(fast_lane_run=400, slow_lane_queue=300)
    stats = timings_report.compute_stats(current, baseline)
    assert stats["wall_execution"] < stats["bl_wall_execution"]
    assert _verdict(current, baseline)["kind"] == "warning"


def test_queue_on_one_branch_does_not_chain_it_to_an_unrelated_branch():
    """A queued plan job finishes after the independent test slices, so its shard is created after
    them too; the replay must not make the shard wait for those slices."""
    baseline = _timings(_raw("plan", 0, 0, 10), _raw("tests", 0, 0, 60),
                        _raw("shard", 10, 10, 60), _raw("gate", 60, 60, 61))
    current = _timings(_raw("plan", 0, 100, 110), _raw("tests", 0, 0, 60),
                       _raw("shard", 110, 110, 160), _raw("gate", 160, 160, 161))
    stats = timings_report.compute_stats(current, baseline)
    assert stats["wall_without_queue"] == stats["bl_wall_without_queue"] == 61
    assert _verdict(current, baseline)["kind"] == "debug"


def test_removing_queue_never_warns_when_wall_time_fell():
    """The estimate follows one trigger per job, so it can undercount a baseline whose gate
    waited on a queued short lane; wall time that fell is never a regression."""
    baseline = _timings(_raw("long", 0, 0, 100), _raw("short", 0, 100, 110), _raw("gate", 110, 110, 210))
    current = _timings(_raw("long", 0, 0, 100), _raw("short", 0, 0, 10), _raw("gate", 100, 100, 200))
    stats = timings_report.compute_stats(current, baseline)
    assert stats["wall"] < stats["bl_wall"]
    assert _verdict(current, baseline)["kind"] == "debug"


def test_an_unrelated_job_finishing_in_the_dispatch_gap_does_not_hide_queue():
    """A queued plan finishes at 59s, independent tests at 60s, and the plan's shard is created
    at 61s: either may have created the shard, and the replay must not pick the tests."""
    baseline = _timings(_raw("plan", 0, 0, 10), _raw("tests", 0, 0, 60),
                        _raw("shard", 12, 12, 62), _raw("gate", 63, 63, 64))
    current = _timings(_raw("plan", 0, 49, 59), _raw("tests", 0, 0, 60),
                       _raw("shard", 61, 61, 111), _raw("gate", 112, 112, 113))
    stats = timings_report.compute_stats(current, baseline)
    assert stats["wall_without_queue"] == stats["bl_wall_without_queue"] == 64
    assert _verdict(current, baseline)["kind"] == "debug"


def test_a_baseline_from_before_created_at_compares_like_for_like():
    """A main baseline saved before the split has no ``created_at``: both runs' wall time is
    then measured from the first start, so the first job's queue is no regression."""
    old = _pipeline()
    for job in old["jobs"]:
        del job["created_at"], job["queue_s"]
    current = _pipeline(detect_queue=180)
    stats = timings_report.compute_stats(current, old)
    assert stats["bl_wall"] == stats["wall"] == 231
    assert stats["bl_wall_execution"] is None and stats["bl_total_queue"] is None
    assert stats["total_queue"] == 180 + 2 + 4, "per-job queue times stay"
    assert _verdict(current, old)["kind"] == "debug"


def test_a_baseline_from_before_created_at_shows_no_split_its_wall_time_leaves_out():
    """Measured from the first start, wall time leaves out the first job's queue: a split
    that counts it would show more queue than the wall time it is part of."""
    old = _timings(_raw("job", 0, 0, 10))
    for job in old["jobs"]:
        del job["created_at"], job["queue_s"]
    current = _timings(_raw("job", 0, 100, 110))
    stats = timings_report.compute_stats(current, old)
    assert stats["wall"] == 10
    assert stats["wall_queue"] is None and stats["wall_execution"] is None
    assert "queue" not in _verdict(current, old)["summary"]


def test_a_job_carried_into_a_rerun_has_no_queue_time():
    """On "re-run failed jobs" the API re-creates the carried-over jobs at the re-run but keeps
    their original start: created_at is after started_at."""
    timings = _timings(
        _raw("detect", 600, 0, 15),                  # carried over from attempt 1
        _raw("lane", 600, 16, 200),                   # carried over from attempt 1
        _raw("retried lane", 600, 610, 800),
        _raw("gate", 801, 805, 815),
    )
    jobs = {job["name"]: job for job in timings["jobs"]}
    assert jobs["lane"]["queue_s"] is None
    assert jobs["lane"]["duration_s"] == 184
    stats = timings_report.compute_stats(timings)
    assert stats["total_queue"] == 10 + 4
    assert stats["wall"] == 815
    assert stats["wall_execution"] + stats["wall_queue"] + stats["wall_between"] == stats["wall"]
    assert min(stats["wall_execution"], stats["wall_queue"], stats["wall_between"]) >= 0


def test_a_job_cancelled_before_a_runner_took_it_only_queued():
    timings = _timings(_raw("lane", 0, 0, 40, conclusion="cancelled", runner_name=None))
    job = timings["jobs"][0]
    assert job["queue_s"] == 40
    assert job["duration_s"] == 0


def test_a_job_cancelled_mid_run_keeps_its_split():
    step = {"name": "Run", "status": "completed", "conclusion": "cancelled",
            "started_at": _ts(5), "completed_at": _ts(40)}
    job = _timings(_raw("lane", 0, 5, 40, conclusion="cancelled", steps=[step]))["jobs"][0]
    assert (job["queue_s"], job["duration_s"]) == (5, 35)


def test_zero_length_jobs_sharing_a_timestamp_end_the_walk():
    timings = _timings(_raw("a", 10, 10, 10), _raw("b", 10, 10, 10))
    assert timings_report.compute_stats(timings)["wall"] == 0


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self.tables[-1].append([])
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self.tables[-1][-1].append("".join(self._cell).strip())
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def test_the_per_job_table_shows_queue_and_execution_in_their_columns():
    parser = _Tables()
    parser.feed(timings_report.generate_html(_pipeline(slow_lane_queue=60), _pipeline()))
    header, *rows = next(t for t in parser.tables if t and t[0] and t[0][0] == "Job")
    assert all(len(row) == len(header) for row in rows), "skipped rows included"
    by_job = {row[0]: dict(zip(header, row)) for row in rows}
    assert by_job["slow lane"]["Queue"] == "1m"
    assert by_job["slow lane"]["Baseline Queue"] == "0.0s"
    assert by_job["slow lane"]["Execution"] == "3m20s"
    assert by_job["skipped lane"]["Execution"] == "skipped"
