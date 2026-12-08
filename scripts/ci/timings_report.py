#!/usr/bin/env python3
"""Collect CI timings and cache transfers from GitHub and generate an HTML diff report.

In CI, the script reads GITHUB_TOKEN, GITHUB_REPOSITORY, GITHUB_RUN_ID, and
GITHUB_SHA from the environment to collect timings via the REST API.

If a baseline JSON file (ci-timings-baseline.json by default) exists, the
report includes per-job/step timing deltas, per-cache archive-byte comparisons,
and a gantt chart overlaying current vs baseline bars.

Usage:
    # Collect from API (CI mode):
    python scripts/ci/timings_report.py

    # Regenerate HTML from saved JSON (testing):
    python scripts/ci/timings_report.py --from-json ci-timings.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import escape
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ci.cache_report import cache_review_status, parse_cache_log, render_cache_html, render_cache_summary

API_BASE = "https://api.github.com"

# Retry policy for GitHub API calls. The repo-scoped GITHUB_TOKEN shares a
# rate-limit budget across every concurrent workflow run; when several PRs
# run CI at once, this report job (which makes dozens of paginated calls)
# regularly hits 403 rate-limit responses. Those are transient — retry with
# backoff, honoring Retry-After / X-RateLimit-Reset when present.
_RETRY_STATUSES = {403, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 5
_MAX_RETRY_WAIT_S = 120.0
# Concurrent job-log downloads for the cache report; a run has ~20-30 jobs.
_LOG_FETCH_WORKERS = 8
_LOG_RETRY_WAIT_S = 1.0


class TimingsUnavailable(Exception):
    """GitHub API data could not be collected (rate limit, outage, ...).

    This is a REPORT job — never a reason to fail the PR's checks. main()
    catches this and exits 0 with a degraded summary.
    """


def _retry_wait_s(headers, attempt: int) -> float:
    """Seconds to wait before the next attempt, honoring server hints."""
    retry_after = (headers.get("Retry-After") or "").strip() if headers else ""
    if retry_after.isascii() and retry_after.isdecimal():
        return min(float(retry_after), _MAX_RETRY_WAIT_S)
    reset = (headers.get("X-RateLimit-Reset") or "").strip() if headers else ""
    remaining = (headers.get("X-RateLimit-Remaining") or "").strip() if headers else ""
    if remaining == "0" and reset.isascii() and reset.isdecimal():
        return min(max(float(reset) - time.time(), 1.0), _MAX_RETRY_WAIT_S)
    return min(2.0 ** attempt * 2.0, _MAX_RETRY_WAIT_S)  # 4s, 8s, 16s, 32s


def _urlopen_with_retry(req: urllib.request.Request):
    """urlopen with backoff on rate-limit/transient statuses.

    Returns (parsed_json, link_header). Raises TimingsUnavailable when
    attempts are exhausted — callers treat that as "no report this run",
    not a job failure.
    """
    last_err: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read()), resp.headers.get("Link", "")
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS:
                break
            wait = _retry_wait_s(e.headers, attempt)
            print(f"GitHub API {e.code} on {req.full_url} — "
                  f"retry {attempt}/{_MAX_ATTEMPTS - 1} in {wait:.0f}s",
                  file=sys.stderr)
            time.sleep(wait)
        except urllib.error.URLError as e:
            last_err = e
            if attempt == _MAX_ATTEMPTS:
                break
            wait = _retry_wait_s(None, attempt)
            print(f"GitHub API connection error on {req.full_url} ({e.reason}) — "
                  f"retry {attempt}/{_MAX_ATTEMPTS - 1} in {wait:.0f}s",
                  file=sys.stderr)
            time.sleep(wait)
    raise TimingsUnavailable(
        f"GitHub API unavailable after {_MAX_ATTEMPTS} attempts: {last_err}"
    )


# ---------------------------------------------------------------------------
# GitHub API helpers
# ---------------------------------------------------------------------------

def api_get(path: str, token: str, params: dict | None = None,
            list_key: str | None = None) -> list | dict:
    """Authenticated GitHub API GET with automatic pagination.

    For list endpoints, pass list_key to extract items from the paginated
    wrapper response (e.g. list_key='jobs' for {'total_count': N, 'jobs': [...]}).
    When list_key is omitted, a non-list response is returned as-is (single object).

    Transient failures (403 rate limit, 429, 5xx, connection errors) are
    retried with backoff; exhausted retries raise TimingsUnavailable.
    """
    url = f"{API_BASE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)

    results: list = []
    while url:
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ci-timings-report",
        })
        data, link_header = _urlopen_with_retry(req)

        if list_key:
            results.extend(data.get(list_key, []))
        elif isinstance(data, list):
            results.extend(data)
        else:
            return data

        next_url = None
        for part in link_header.split(","):
            part = part.strip()
            if 'rel="next"' in part:
                next_url = part[part.find("<") + 1:part.find(">")]
                break
        url = next_url

    return results


def _job_log(job_id: int, repo: str, token: str) -> str:
    # One retry, at most ~1 s later: concurrent downloads can hit a rate-limit or 5xx blip together,
    # and a lost log becomes a gap in the main-push baseline. Waiting out a long limit is not worth
    # holding the required gate job open, so the job falls back to "unavailable" instead.
    # HTTP errors become a bare status: the signed blob URL must not reach the public report.
    try:
        return _job_log_once(job_id, repo, token)
    except urllib.error.HTTPError as error:
        if error.code not in _RETRY_STATUSES:
            raise OSError(f"job log HTTP {error.code}") from error
        wait = _retry_wait_s(error.headers, 0)
    except OSError:
        wait = _LOG_RETRY_WAIT_S
    time.sleep(min(wait, _LOG_RETRY_WAIT_S))
    try:
        return _job_log_once(job_id, repo, token)
    except urllib.error.HTTPError as error:
        raise OSError(f"job log HTTP {error.code}") from error


def _job_log_once(job_id: int, repo: str, token: str) -> str:
    request = urllib.request.Request(f"{API_BASE}/repos/{repo}/actions/jobs/{job_id}/logs", headers={
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ci-timings-report",
    })
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8-sig", errors="replace")


def _job_cache_entries(job_id: int, steps: list[dict], repo: str, token: str) -> list[dict]:
    return parse_cache_log(_job_log(job_id, repo, token), steps)


def _collect_cache_data(jobs: list[dict], repo: str, token: str) -> dict:
    wanted: dict[int, dict] = {}
    for job in jobs:
        job_id = job.get("job_id")
        if not is_skipped(job) and job_id and job_id not in wanted:
            wanted[job_id] = job
    # The report runs inside the required gate job, so its wall time holds the merge check open.
    # Downloading ~20 logs one after another was most of it (~10 s); they are independent.
    # Each worker parses its own log, so only the small parsed entries outlive a download.
    with ThreadPoolExecutor(max_workers=_LOG_FETCH_WORKERS) as pool:
        parsed_logs = {
            job_id: pool.submit(_job_cache_entries, job_id, job["steps"], repo, token)
            for job_id, job in wanted.items()
        }
    entries, unavailable = [], []
    for job_id, job in wanted.items():
        name = " / ".join(part for part in (job["workflow_name"], job["name"]) if part)
        try:
            parsed = parsed_logs[job_id].result()
        except OSError as error:
            print(f"Cache data unavailable for {name}: {error}", file=sys.stderr)
            unavailable.append(name)
            continue
        entries.extend(dict(entry, job=name, job_id=job_id, job_url=job["html_url"]) for entry in parsed)
    return {"entries": entries, "unavailable_jobs": unavailable}


def parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts)


def dur_s(started: str | None, completed: str | None) -> float | None:
    s = parse_ts(started)
    e = parse_ts(completed)
    if not s or not e:
        return None
    return (e - s).total_seconds()


def is_skipped(job: dict) -> bool:
    """A job is 'skipped' when GitHub didn't actually run it.

    Skipped jobs have conclusion == 'skipped' and typically have null or
    equal started_at/completed_at timestamps, yielding duration_s of None
    or 0. They should be excluded from delta comparisons, gantt bars,
    regression tables, and aggregate stats (wall/compute).
    """
    return job.get("conclusion") == "skipped"


# ---------------------------------------------------------------------------
# Timings collection
# ---------------------------------------------------------------------------

def _normalize_job(raw: dict) -> dict:
    steps = []
    for step in (raw.get("steps") or []):
        steps.append({
            "name": step.get("name", ""),
            "number": step.get("number", 0),
            "status": step.get("status", ""),
            "conclusion": step.get("conclusion", ""),
            "started_at": step.get("started_at"),
            "completed_at": step.get("completed_at"),
            "duration_s": dur_s(step.get("started_at"), step.get("completed_at")),
        })
    # The jobs API creates a job (status ``queued``) once its ``needs:`` are
    # done; ``started_at`` is when a runner picked it up. Queue time is that
    # gap, execution time (``duration_s``) is started → completed.
    created, started, completed = raw.get("created_at"), raw.get("started_at"), raw.get("completed_at")
    queue_s = dur_s(created, started)
    if queue_s is not None and queue_s < 0:
        # A job carried over into a re-run attempt keeps its original start
        # but is re-created at the re-run: its queue time is unknown.
        created, queue_s = started, None
    elif raw.get("conclusion") == "cancelled" and not raw.get("runner_name") and not steps:
        # Cancelled while still queued: the API stamps started_at at creation,
        # but no runner ever took it, so its whole lifetime was queue.
        started, queue_s = completed, dur_s(created, completed)
    return {
        "name": raw.get("name", "unknown"),
        "workflow_name": raw.get("_workflow_name", ""),
        "job_id": raw.get("id"),
        "status": raw.get("status", ""),
        "conclusion": raw.get("conclusion", ""),
        "created_at": created,
        "started_at": started,
        "completed_at": completed,
        "queue_s": queue_s,
        "duration_s": dur_s(started, completed),
        "html_url": raw.get("html_url", ""),
        "steps": steps,
    }


_Window = tuple[datetime, datetime, datetime]  # (created, started, completed)


# GitHub creates a job a second or two after the last of its ``needs:``
# finishes; any job completing this close before the latest one may be that
# last need instead.
_DISPATCH_WINDOW_S = 5.0


def _triggers(job: _Window, ran: list[_Window]) -> list[_Window]:
    """The jobs whose completion may have created ``job``, latest completion first.

    Timestamps alone don't say which of the jobs that completed just before
    ``job`` was created is its last need: an unrelated job can finish in the
    dispatch gap. Strictly earlier completion keeps chains finite when
    zero-length jobs share one timestamp.
    """
    created, _, completed = job
    preds = sorted((w for w in ran if w[2] <= created and w[2] < completed), key=lambda w: w[2], reverse=True)
    return [w for w in preds if (preds[0][2] - w[2]).total_seconds() <= _DISPATCH_WINDOW_S]


def _critical_path(ran: list[_Window]) -> tuple[float, float]:
    """(execution, queue) seconds along the chain that ends with the last job to finish.

    Each step goes to the latest-completing of the job's possible triggers
    (``_triggers``): what the report shows, not a verdict input.
    """
    execution = queue = 0.0
    job: _Window | None = max(ran, key=lambda w: w[2])
    while job is not None:
        created, started, completed = job
        execution += (completed - started).total_seconds()
        queue += max((started - created).total_seconds(), 0.0)
        job = next(iter(_triggers(job, ran)), None)
    return execution, queue


def _wall_without_queue(ran: list[_Window]) -> float:
    """An estimate of the wall time had every job started the moment it was created.

    Replays the run with queue removed: each job begins after one of its
    possible triggers (``_triggers``) finishes in the replay, plus the
    dispatch gap it really had, taking whichever trigger lets it begin
    earliest. Timestamps don't give a job's real ``needs:``: queueing
    reorders completions, so chaining a job behind everything that finished
    before it would link unrelated branches. Following one trigger ignores
    the job's other needs, so this undercounts; every job counts as an end
    point, so a slower lane hidden behind another lane's queue still shows.
    With no queue it equals the wall time.
    """
    t0 = min(w[0] for w in ran)
    replayed: dict[_Window, float] = {}
    for job in sorted(ran, key=lambda w: w[2]):  # a trigger completes before its job
        created, started, completed = job
        ready = min((replayed[t] + (created - t[2]).total_seconds() for t in _triggers(job, ran)),
                    default=(created - t0).total_seconds())
        replayed[job] = ready + (completed - started).total_seconds()
    return max(replayed.values())


def wall_breakdown(jobs: list[dict]) -> dict:
    """The run's wall time, split into execution, queue and between-jobs time.

    ``wall`` runs from the first job's creation to the last job's completion.
    The split follows the critical path (``_critical_path``): ``execution``
    is its jobs' started → completed, ``queue`` their created → started
    (waiting for a runner), and ``between`` the rest: dispatch gaps and any
    time before the chain's first job was created. Together they add up to
    ``wall``. ``without_queue`` is ``_wall_without_queue``.
    ``since_first_start`` is the wall time timings before this split
    measured (first start → last completion), for comparing with them.

    Timings recorded before jobs carried ``created_at`` (older baselines)
    get only ``since_first_start``.
    """
    split = {"wall": None, "execution": None, "queue": None, "between": None,
             "without_queue": None, "since_first_start": None}
    windows = [(parse_ts(j.get("created_at")), parse_ts(j.get("started_at")), parse_ts(j.get("completed_at")))
               for j in jobs if not is_skipped(j)]
    windows = [(c, s, e) for c, s, e in windows if s and e]
    if not windows:
        return split
    end = max(e for _, _, e in windows)
    split["since_first_start"] = (end - min(s for _, s, _ in windows)).total_seconds()
    ran = [(c, s, e) for c, s, e in windows if c]
    if len(ran) < len(windows):
        return split

    wall = (end - min(c for c, _, _ in ran)).total_seconds()
    execution, queue = _critical_path(ran)
    return {**split, "wall": wall, "execution": execution, "queue": queue,
            "between": max(wall - execution - queue, 0.0), "without_queue": _wall_without_queue(ran)}


def _sum_or_none(jobs: list[dict], key: str) -> float | None:
    """Sum of the known ``key`` values; None when no job has one (older timings)."""
    known = [v for v in (j.get(key) for j in jobs) if v is not None]
    return sum(known) if known else None


def close_running_job(raw: dict, last_step: str = "") -> dict | None:
    """The job this report runs in, as completed at its last finished step.

    The report runs as trailing steps of the gate job, which the API still
    lists as ``in_progress``. Dropping it like other unfinished jobs would
    leave the gate out of every report and baseline. Its finished steps (the
    verdict) are the work it did before the report started; the report's own
    steps are excluded, as they were when the report was a job of its own.

    ``last_step`` names the job's final own step. Report steps that finish
    before collection (the PR-only baseline restore) come after it and are
    cut, so a PR's gate time compares like for like with main's baseline.
    """
    done = [s for s in (raw.get("steps") or []) if s.get("status") == "completed" and s.get("completed_at")]
    names = [s.get("name") for s in done]
    if last_step in names:
        done = done[:names.index(last_step) + 1]
    if not raw.get("started_at") or not done:
        return None
    failed = any(s.get("conclusion") == "failure" for s in done)
    return {**raw, "steps": done, "status": "completed",
            "conclusion": "failure" if failed else "success",
            "completed_at": max(s["completed_at"] for s in done)}


def collect_timings(token: str, repo: str, run_id: str, head_sha: str,
                    current_runner: str = "", last_step: str = "") -> dict:
    """Collect job/step timings from the GitHub API.

    1. Get orchestrator run's direct jobs (detect, all-checks-pass, etc.).
       Skip workflow-call placeholder jobs (step name starts with
       "Run ./.github/workflows/").
    2. Find sub-workflow runs via head_sha + event=workflow_call.
    3. Get each sub-workflow run's jobs with full step timing.
    """
    owner, repo_name = repo.split("/")

    # Orchestrator run info
    run_info = api_get(f"/repos/{owner}/{repo_name}/actions/runs/{run_id}", token)
    created_at = run_info.get("created_at", "")

    # Orchestrator direct jobs
    orch_jobs = api_get(f"/repos/{owner}/{repo_name}/actions/runs/{run_id}/jobs",
                        token, list_key="jobs")

    direct = []
    running_ids = set()  # this report's own job: no log until it finishes
    for job in orch_jobs:
        steps = job.get("steps") or []
        if any(s.get("name", "").startswith("Run ./.github/workflows/") for s in steps):
            continue  # workflow-call placeholder
        if job.get("status") in ("in_progress", "queued"):
            # This job (matched by runner) counts up to its last own step.
            closed = (close_running_job(job, last_step)
                      if current_runner and job.get("runner_name") == current_runner else None)
            if closed is not None:
                direct.append(closed)
                running_ids.add(closed.get("id"))
            continue
        direct.append(job)

    # Sub-workflow runs
    sub_runs = api_get(f"/repos/{owner}/{repo_name}/actions/runs", token, params={
        "head_sha": head_sha,
        "event": "workflow_call",
        "per_page": 100,
    }, list_key="workflow_runs")
    sub_runs = [r for r in sub_runs if r.get("created_at", "") >= created_at]

    sub_jobs_raw = []
    for sr in sub_runs:
        sr_id = sr["id"]
        sr_name = sr.get("name", "")
        sr_jobs = api_get(f"/repos/{owner}/{repo_name}/actions/runs/{sr_id}/jobs",
                          token, list_key="jobs")
        for j in sr_jobs:
            j["_workflow_name"] = sr_name
            j["_workflow_run_id"] = sr_id
            sub_jobs_raw.append(j)

    # Normalize + sort
    all_jobs = [_normalize_job(j) for j in direct + sub_jobs_raw]
    all_jobs = [j for j in all_jobs if j["status"] not in ("in_progress", "queued")]
    all_jobs.sort(key=lambda j: j.get("started_at") or "")

    return {
        "run_id": run_id,
        "head_sha": head_sha,
        "created_at": created_at,
        "is_main": (run_info.get("head_branch") == "main"
                    and bool(run_info.get("event"))
                    and run_info["event"] not in ("pull_request", "pull_request_target")),
        "jobs": all_jobs,
        "cache_data": _collect_cache_data([j for j in all_jobs if j["job_id"] not in running_ids],
                                          repo, token),
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f}s"
    m = int(seconds // 60)
    s = seconds % 60
    if s == 0:
        return f"{m}m"
    return f"{m}m{s:.0f}s"


def fmt_delta(current: float | None, baseline: float | None) -> tuple[str, str]:
    """Return (text, css_class) for a delta."""
    if current is None or baseline is None:
        return ("—", "neutral")
    delta = current - baseline
    if baseline == 0:
        pct_str = "new" if delta > 0 else "0%"
    else:
        pct = (delta / baseline) * 100
        pct_str = f"{pct:+.1f}%"
    if abs(delta) < 1.0:
        cls = "neutral"
    elif delta > 0:
        cls = "slower"
    else:
        cls = "faster"
    sign = "+" if delta >= 0 else ""
    return (f"{sign}{delta:.1f}s ({pct_str})", cls)


def nice_ticks(max_seconds: float, num_ticks: int = 8) -> list[int]:
    if max_seconds <= 0:
        return [0]
    raw = max_seconds / num_ticks
    for nice in [5, 10, 15, 30, 60, 120, 180, 300, 600, 900, 1800, 3600, 7200]:
        if nice >= raw:
            step = nice
            break
    else:
        step = max(int(raw), 3600)
    return list(range(0, int(max_seconds) + step + 1, step))


def fmt_tick(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if s == 0:
        return f"{m}m"
    return f"{m}m{s}s"


# ---------------------------------------------------------------------------
# Stats computation
# ---------------------------------------------------------------------------

def compute_stats(timings: dict, baseline: dict | None = None) -> dict:
    jobs_all = timings.get("jobs", [])
    jobs = [j for j in jobs_all if not is_skipped(j)]
    bl_jobs_all = (baseline or {}).get("jobs", [])
    bl_jobs = [j for j in bl_jobs_all if not is_skipped(j)]
    bl_map = {j["name"]: j for j in bl_jobs}

    # Wall time and its critical-path split (skipped jobs have no real timestamps)
    wall = wall_breakdown(jobs)
    bl_wall = wall_breakdown(bl_jobs)
    if wall["wall"] is None or (baseline and bl_wall["wall"] is None):
        # Timings from before the split measured wall time from the first
        # start: measure both runs that way, or the first job's queue would
        # read as a regression. That wall time leaves out queue the split
        # counts, so the split is dropped too; per-job queue times stay.
        wall = {key: None for key in wall} | {"wall": wall["since_first_start"]}
        bl_wall = {key: None for key in bl_wall} | {"wall": bl_wall["since_first_start"]}
    compute = sum(j.get("duration_s") or 0 for j in jobs)
    bl_compute = sum(j.get("duration_s") or 0 for j in bl_jobs) if baseline else None

    # Per-job deltas (skipped excluded)
    faster = 0
    slower = 0
    unchanged = 0
    no_baseline = 0
    for j in jobs:
        bl = bl_map.get(j["name"])
        if not bl:
            no_baseline += 1
            continue
        cur_d = j.get("duration_s") or 0
        bl_d = bl.get("duration_s") or 0
        if abs(cur_d - bl_d) < 1.0:
            unchanged += 1
        elif cur_d > bl_d:
            slower += 1
        else:
            faster += 1

    skipped = sum(1 for j in jobs_all if is_skipped(j))
    bl_skipped = sum(1 for j in bl_jobs_all if is_skipped(j))

    return {
        "wall": wall["wall"] or 0.0,
        "wall_execution": wall["execution"],
        "wall_queue": wall["queue"],
        "wall_between": wall["between"],
        "wall_without_queue": wall["without_queue"],
        "compute": compute,
        "bl_wall": bl_wall["wall"],
        "bl_wall_execution": bl_wall["execution"],
        "bl_wall_queue": bl_wall["queue"],
        "bl_wall_between": bl_wall["between"],
        "bl_wall_without_queue": bl_wall["without_queue"],
        "bl_compute": bl_compute,
        "faster": faster,
        "slower": slower,
        "unchanged": unchanged,
        "no_baseline": no_baseline,
        "skipped": skipped,
        "bl_skipped": bl_skipped,
        # Runner-queue time summed over every job, parallel lanes included.
        "total_queue": _sum_or_none(jobs, "queue_s"),
        "bl_total_queue": _sum_or_none(bl_jobs, "queue_s"),
        "total_jobs": len(jobs_all),
    }


# ---------------------------------------------------------------------------
# HTML generation
# ---------------------------------------------------------------------------

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
  background: #0d1117; color: #e6edf3; line-height: 1.5; padding: 24px;
}
h1 { font-size: 24px; border-bottom: 1px solid #30363d; padding-bottom: 12px; margin-bottom: 8px; }
.meta { color: #8b949e; font-size: 13px; margin-bottom: 24px; }
h2 { font-size: 18px; margin: 32px 0 12px; }

/* Stats cards */
.stats { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 24px; }
.stat-card {
  background: #161b22; border: 1px solid #30363d; border-radius: 8px;
  padding: 14px 18px; min-width: 140px;
}
.stat-label { font-size: 12px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.5px; }
.stat-value { font-size: 22px; font-weight: 600; margin: 4px 0; }
.stat-delta { font-size: 13px; }
.faster { color: #3fb950; }
.slower { color: #f85149; }
.neutral { color: #8b949e; }

/* Gantt */
.gantt-wrap { overflow-x: auto; }
.gantt { min-width: 700px; }
.gantt-row { display: flex; align-items: center; height: 28px; }
.gantt-label {
  width: 220px; padding-right: 12px; text-align: right;
  font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.gantt-track { flex: 1; position: relative; height: 100%; border-left: 1px solid #21262d; }
.gantt-bar {
  position: absolute; height: 18px; border-radius: 3px;
  display: flex; align-items: center; justify-content: center;
  font-size: 10px; color: transparent; overflow: hidden;
  transition: color 0.15s;
}
.gantt-bar:hover { color: #fff; z-index: 10; }
.gantt-bar.current { background: #1f6feb; top: 5px; z-index: 2; }
.gantt-bar.queue {
  background: repeating-linear-gradient(
    45deg, #30363d, #30363d 3px, transparent 3px, transparent 6px
  );
  top: 5px; z-index: 1; opacity: 0.6;
}
.gantt-bar.baseline {
  background: transparent; border: 1px dashed #8b949e; top: 2px; height: 24px; z-index: 1;
}
.gantt-axis { display: flex; height: 20px; position: relative; border-top: 1px solid #30363d; margin-top: 4px; }
.gantt-tick { position: absolute; font-size: 10px; color: #8b949e; transform: translateX(-50%); top: 4px; }
.gantt-tick::before { content: ''; position: absolute; top: -4px; left: 50%; width: 1px; height: 4px; background: #30363d; }
.legend { display: flex; gap: 16px; margin-top: 8px; font-size: 12px; color: #8b949e; }
.legend-swatch { display: inline-block; width: 16px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }

/* Tables */
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 16px; }
th, td { border: 1px solid #30363d; padding: 6px 10px; text-align: left; }
th { background: #161b22; font-weight: 600; position: sticky; top: 0; }
tr:hover td { background: #161b22; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.job-name { font-weight: 500; }

/* Step details */
details { margin-bottom: 8px; background: #161b22; border: 1px solid #30363d; border-radius: 6px; }
summary { padding: 8px 12px; cursor: pointer; font-weight: 500; font-size: 14px; user-select: none; }
summary:hover { background: #21262d; }
details[open] summary { border-bottom: 1px solid #30363d; }
details table { border: none; margin: 0; }
details td, details th { font-size: 12px; }

/* Worst regressions */
.regressions { margin-bottom: 24px; }
.regressions table { font-size: 13px; }
.tag {
  display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 11px; font-weight: 500;
}
.tag.slow { background: rgba(248,81,73,0.15); color: #f85149; }
.tag.fast { background: rgba(63,185,80,0.15); color: #3fb950; }
"""


def _gantt_bars(timings: dict, baseline: dict | None) -> str:
    """Render the gantt chart HTML.

    The current timeline starts at t=0, the earliest job creation (queue
    bars start there). Each baseline bar is drawn from its current job's
    start, so durations compare directly; the axis spans both.
    """
    jobs = [j for j in timings.get("jobs", [])
            if j.get("started_at") and j.get("completed_at") and not is_skipped(j)]
    bl_map = {j["name"]: j for j in (baseline or {}).get("jobs", [])}

    # Current run: relative offsets from the earliest job creation (queue
    # bars start there), falling back to starts for timings without it
    cur_starts = [s for s in (parse_ts(j.get("created_at") or j.get("started_at")) for j in jobs)
                  if s is not None]
    cur_ends = [e for e in (parse_ts(j.get("completed_at")) for j in jobs) if e is not None]
    if not cur_starts or not cur_ends:
        return '<p style="color:#8b949e">No timing data available.</p>'
    cur_t0 = min(cur_starts)
    cur_max = (max(cur_ends) - cur_t0).total_seconds()

    # Baseline run: max duration (for axis scale only — bars are aligned
    # to the current job's start, not to the baseline timeline)
    bl_max_dur = 0.0
    for bl_j in bl_map.values():
        if is_skipped(bl_j):
            continue
        s = parse_ts(bl_j.get("started_at"))
        e = parse_ts(bl_j.get("completed_at"))
        if s is not None and e is not None:
            bl_max_dur = max(bl_max_dur, (e - s).total_seconds())

    total_s = max(cur_max, bl_max_dur)
    if total_s <= 0:
        total_s = 1

    rows = []
    for j in jobs:
        s = parse_ts(j.get("started_at"))
        e = parse_ts(j.get("completed_at"))
        if s is None or e is None:
            continue
        left = (s - cur_t0).total_seconds() / total_s * 100
        width = max((e - s).total_seconds() / total_s * 100, 0.5)  # min 0.5% for visibility
        dur = j.get("duration_s") or 0

        bl = bl_map.get(j["name"])
        bl_bar = ""
        if bl and not is_skipped(bl):
            bl_s = parse_ts(bl.get("started_at"))
            bl_e = parse_ts(bl.get("completed_at"))
            if bl_s is not None and bl_e is not None:
                # Align baseline bar to the current job's start so the
                # two durations are directly comparable — the baseline's
                # own queue/position is irrelevant for a duration diff.
                bl_left = left
                bl_width = max((bl_e - bl_s).total_seconds() / total_s * 100, 0.5)
                bl_dur = bl.get("duration_s") or 0
                bl_bar = (
                    f'<div class="gantt-bar baseline" '
                    f'style="left:{bl_left:.2f}%;width:{bl_width:.2f}%" '
                    f'title="baseline: {fmt_dur(bl_dur)}"></div>'
                )

        name_display = escape(j["name"])
        if j.get("workflow_name"):
            name_display = f'{escape(j["workflow_name"])} / {escape(j["name"])}'

        delta_info = ""
        if bl and not is_skipped(bl) and bl.get("duration_s") is not None:
            d_text, _d_cls = fmt_delta(dur, bl.get("duration_s"))
            delta_info = f' — {d_text}'

        # Queue bar: time the job waited for a runner (created → started)
        queue_bar = ""
        queue_s = j.get("queue_s")
        if queue_s and queue_s >= 1.0:
            queue_left = (s - cur_t0).total_seconds() - queue_s
            queue_left_pct = max(queue_left / total_s * 100, 0)
            queue_width_pct = max(queue_s / total_s * 100, 0.3)
            queue_bar = (
                f'<div class="gantt-bar queue" '
                f'style="left:{queue_left_pct:.2f}%;width:{queue_width_pct:.2f}%" '
                f'title="{escape(j["name"])} — queued: {fmt_dur(queue_s)}"></div>'
            )

        rows.append(
            f'<div class="gantt-row">'
            f'<div class="gantt-label" title="{escape(j["name"])}">{name_display}</div>'
            f'<div class="gantt-track">'
            f'{bl_bar}'
            f'{queue_bar}'
            f'<div class="gantt-bar current" '
            f'style="left:{left:.2f}%;width:{width:.2f}%" '
            f'title="{escape(j["name"])}: {fmt_dur(dur)}{delta_info}"></div>'
            f'</div></div>'
        )

    # Axis
    ticks = nice_ticks(total_s)
    tick_html = "".join(
        f'<span class="gantt-tick" style="left:{(t / total_s * 100):.1f}%">{fmt_tick(t)}</span>'
        for t in ticks
    )
    axis = f'<div class="gantt-axis"><div class="gantt-track">{tick_html}</div></div>'

    legend = (
        '<div class="legend">'
        '<span><span class="legend-swatch" style="background:#1f6feb"></span>Running</span>'
        '<span><span class="legend-swatch" style="background:repeating-linear-gradient(45deg,#30363d,#30363d 3px,transparent 3px,transparent 6px);opacity:0.6"></span>Queued (waiting for a runner)</span>'
    )
    if baseline:
        legend += '<span><span class="legend-swatch" style="border:1px dashed #8b949e"></span>Baseline (main)</span>'
    legend += '</div>'

    return f'<div class="gantt-wrap"><div class="gantt">{"".join(rows)}{axis}</div></div>{legend}'


def _duration_card(label: str, value: float | None, baseline: float | None) -> str:
    delta = ""
    if value is not None and baseline is not None:
        d, cls = fmt_delta(value, baseline)
        delta = f'<span class="stat-delta {cls}">{d}</span>'
    return (f'<div class="stat-card"><span class="stat-label">{escape(label)}</span>'
            f'<div class="stat-value">{fmt_dur(value)}</div>{delta}</div>')


def _stats_cards(stats: dict) -> str:
    cards = [
        _duration_card("Wall Time", stats["wall"], stats["bl_wall"]),
        _duration_card("Wall: Execution", stats["wall_execution"], stats["bl_wall_execution"]),
        _duration_card("Wall: Queue", stats["wall_queue"], stats["bl_wall_queue"]),
        _duration_card("Wall: Between Jobs", stats["wall_between"], stats["bl_wall_between"]),
        _duration_card("Wall Without Queue (est.)", stats["wall_without_queue"], stats["bl_wall_without_queue"]),
        _duration_card("Total Compute", stats["compute"], stats["bl_compute"]),
        _duration_card("Total Queue", stats["total_queue"], stats["bl_total_queue"]),
        f'<div class="stat-card"><span class="stat-label">Jobs Faster</span>'
        f'<div class="stat-value faster">{stats["faster"]}</div></div>',
        f'<div class="stat-card"><span class="stat-label">Jobs Slower</span>'
        f'<div class="stat-value slower">{stats["slower"]}</div></div>',
        f'<div class="stat-card"><span class="stat-label">Unchanged</span>'
        f'<div class="stat-value neutral">{stats["unchanged"]}</div></div>',
        f'<div class="stat-card"><span class="stat-label">Skipped</span>'
        f'<div class="stat-value neutral">{stats["skipped"]}</div></div>',
        f'<div class="stat-card"><span class="stat-label">No Baseline</span>'
        f'<div class="stat-value neutral">{stats["no_baseline"]}</div></div>',
    ]
    return f'<div class="stats">{"".join(cards)}</div>'


def _job_table(timings: dict, baseline: dict | None) -> str:
    bl_map = {j["name"]: j for j in (baseline or {}).get("jobs", [])}
    rows = []
    for j in timings.get("jobs", []):
        name = escape(j["name"])
        if j.get("workflow_name"):
            name = f'{escape(j["workflow_name"])} / {escape(j["name"])}'

        concl = j.get("conclusion", "")
        concl_icon = {"success": "✓", "failure": "✗", "skipped": "⊘"}.get(concl, "?")
        concl_cls = {"success": "faster", "failure": "slower", "skipped": "neutral"}.get(concl, "neutral")

        if is_skipped(j):
            rows.append(
                f'<tr>'
                f'<td class="job-name">{name}</td>'
                + '<td class="num neutral">—</td>' * 3 +
                '<td class="num neutral">skipped</td>'
                + '<td class="num neutral">—</td>' * 2 +
                f'<td class="{concl_cls}" style="text-align:center">{concl_icon}</td>'
                f'</tr>'
            )
            continue

        dur = j.get("duration_s")
        queue = j.get("queue_s")
        bl = bl_map.get(j["name"])
        bl_dur = bl.get("duration_s") if bl and not is_skipped(bl) else None
        bl_queue = bl.get("queue_s") if bl and not is_skipped(bl) else None
        delta_text, delta_cls = fmt_delta(dur, bl_dur)
        queue_delta_text, queue_delta_cls = fmt_delta(queue, bl_queue)

        rows.append(
            f'<tr>'
            f'<td class="job-name">{name}</td>'
            f'<td class="num">{fmt_dur(queue)}</td>'
            f'<td class="num">{fmt_dur(bl_queue)}</td>'
            f'<td class="num {queue_delta_cls}">{queue_delta_text}</td>'
            f'<td class="num">{fmt_dur(dur)}</td>'
            f'<td class="num">{fmt_dur(bl_dur)}</td>'
            f'<td class="num {delta_cls}">{delta_text}</td>'
            f'<td class="{concl_cls}" style="text-align:center">{concl_icon}</td>'
            f'</tr>'
        )

    return (
        '<table><thead><tr>'
        '<th>Job</th><th class="num">Queue</th><th class="num">Baseline Queue</th>'
        '<th class="num">Δ Queue</th><th class="num">Execution</th>'
        '<th class="num">Baseline Execution</th><th class="num">Δ Execution</th><th>Status</th>'
        '</tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
    )


def _step_details(timings: dict, baseline: dict | None) -> str:
    bl_map = {j["name"]: j for j in (baseline or {}).get("jobs", [])}
    blocks = []
    for j in timings.get("jobs", []):
        if not j.get("steps"):
            continue
        if is_skipped(j):
            continue
        bl = bl_map.get(j["name"], {})
        bl_steps = {s["name"]: s for s in bl.get("steps", [])}

        dur = j.get("duration_s") or 0
        queue = j.get("queue_s")
        bl_dur = bl.get("duration_s") if bl and not is_skipped(bl) else None
        delta_text, delta_cls = fmt_delta(dur, bl_dur)

        summary_text = f'{escape(j["name"])} — {fmt_dur(dur)}'
        if queue is not None and queue >= 1.0:
            summary_text += f' <span class="neutral">(queued {fmt_dur(queue)})</span>'
        if bl_dur is not None:
            summary_text += f' <span class="{delta_cls}">({delta_text})</span>'

        step_rows = []
        for s in j["steps"]:
            s_dur = s.get("duration_s")
            bl_s = bl_steps.get(s["name"])
            bl_s_dur = bl_s.get("duration_s") if bl_s else None
            s_delta, s_cls = fmt_delta(s_dur, bl_s_dur)

            step_rows.append(
                f'<tr>'
                f'<td>{escape(s["name"])}</td>'
                f'<td class="num">{fmt_dur(s_dur)}</td>'
                f'<td class="num">{fmt_dur(bl_s_dur)}</td>'
                f'<td class="num {s_cls}">{s_delta}</td>'
                f'</tr>'
            )

        blocks.append(
            f'<details><summary>{summary_text}</summary>'
            f'<table><thead><tr>'
            '<th>Step</th><th class="num">Current</th><th class="num">Baseline</th>'
            '<th class="num">Delta</th>'
            f'</tr></thead><tbody>{"".join(step_rows)}</tbody></table>'
            f'</details>'
        )

    return "".join(blocks) if blocks else '<p style="color:#8b949e">No step data available.</p>'


def _regressions(timings: dict, baseline: dict | None) -> str:
    """Show top 10 biggest absolute regressions/improvements across all steps."""
    if not baseline:
        return ""
    bl_map = {j["name"]: j for j in baseline.get("jobs", [])}

    deltas = []  # (abs_delta, job_name, step_name, current, baseline, is_slower)
    for j in timings.get("jobs", []):
        if is_skipped(j):
            continue
        bl = bl_map.get(j["name"])
        if not bl or is_skipped(bl):
            continue
        bl_steps = {s["name"]: s for s in bl.get("steps", [])}
        for s in j.get("steps", []):
            bl_s = bl_steps.get(s["name"])
            if not bl_s:
                continue
            cur = s.get("duration_s") or 0
            bl_d = bl_s.get("duration_s") or 0
            diff = cur - bl_d
            if abs(diff) < 1.0:
                continue
            deltas.append((abs(diff), diff, j["name"], s["name"], cur, bl_d))

    deltas.sort(key=lambda x: x[0], reverse=True)
    top = deltas[:10]
    if not top:
        return ""

    rows = []
    for _, diff, job, step, cur, bl_d in top:
        tag = f'<span class="tag {"slow" if diff > 0 else "fast"}">{"+" if diff > 0 else ""}{diff:.1f}s</span>'
        rows.append(
            f'<tr>'
            f'<td class="job-name">{escape(job)}</td>'
            f'<td>{escape(step)}</td>'
            f'<td class="num">{fmt_dur(cur)}</td>'
            f'<td class="num">{fmt_dur(bl_d)}</td>'
            f'<td>{tag}</td>'
            f'</tr>'
        )

    return (
        '<div class="regressions">'
        '<table><thead><tr>'
        '<th>Job</th><th>Step</th><th class="num">Current</th><th class="num">Baseline</th>'
        '<th>Delta</th>'
        '</tr></thead><tbody>' + "".join(rows) + '</tbody></table>'
        '</div>'
    )


def generate_html(timings: dict, baseline: dict | None = None) -> str:
    stats = compute_stats(timings, baseline)

    sha_short = (timings.get("head_sha") or "")[:7]
    run_id = timings.get("run_id", "?")
    created = timings.get("created_at", "")

    bl_info = ""
    if baseline:
        bl_sha = (baseline.get("head_sha") or "")[:7]
        bl_info = f' | Baseline: <code>{bl_sha}</code> (main)'

    html = (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n'
        f'<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<title>CI Timing Report — {sha_short}</title>\n'
        f'<style>{CSS}</style>\n'
        f'</head>\n<body>\n'
        f'<h1>CI Timing Report</h1>\n'
        f'<div class="meta">Run <code>{escape(run_id)}</code> | SHA <code>{sha_short}</code>'
        f' | Generated {escape(created)}{bl_info}</div>\n'
    )

    html += '<h2>Global Stats</h2>\n'
    html += _stats_cards(stats)

    if baseline:
        html += '<h2>Top Regressions & Improvements</h2>\n'
        html += _regressions(timings, baseline)

    html += '<h2>Gantt Chart</h2>\n'
    html += _gantt_bars(timings, baseline)

    html += '<h2>Per-Job Comparison</h2>\n'
    html += _job_table(timings, baseline)

    html += '<h2>Step Details</h2>\n'
    html += _step_details(timings, baseline)

    html += render_cache_html(timings, baseline)
    html += '</body>\n</html>\n'
    return html


# ---------------------------------------------------------------------------
# Markdown summary for $GITHUB_STEP_SUMMARY
# ---------------------------------------------------------------------------

def generate_summary(timings: dict, baseline: dict | None = None) -> str:
    stats = compute_stats(timings, baseline)

    lines = ["## CI Timing Summary\n"]

    # Global stats table
    lines.append("| Metric | Current | Baseline | Delta |")
    lines.append("|--------|---------|----------|-------|")

    rows = [
        ("Wall time", "wall", "bl_wall"),
        ("↳ execution (critical path)", "wall_execution", "bl_wall_execution"),
        ("↳ queue (critical path)", "wall_queue", "bl_wall_queue"),
        ("↳ between jobs", "wall_between", "bl_wall_between"),
        ("Wall time without queue (estimate)", "wall_without_queue", "bl_wall_without_queue"),
        ("Total compute", "compute", "bl_compute"),
        ("Total queue (all jobs)", "total_queue", "bl_total_queue"),
    ]
    for label, key, bl_key in rows:
        cur, bl = stats[key], stats[bl_key]
        delta = fmt_delta(cur, bl)[0] if cur is not None and bl is not None else ""
        lines.append(f"| {label} | {fmt_dur(cur)} | {fmt_dur(bl)} | {delta} |")

    lines.append(f"| Jobs faster | {stats['faster']} | — | — |")
    lines.append(f"| Jobs slower | {stats['slower']} | — | — |")
    lines.append(f"| Jobs unchanged | {stats['unchanged']} | — | — |")
    lines.append(f"| Jobs skipped | {stats['skipped']} | {stats['bl_skipped']} | — |")
    lines.append(f"| Jobs without baseline | {stats['no_baseline']} | — | — |")
    lines.append("")

    return "\n".join(lines) + render_cache_summary(timings, baseline)


# ---------------------------------------------------------------------------
# Review status JSON for the unified PR comment
# ---------------------------------------------------------------------------

# Wall-time regressions above this fraction of baseline are "warning" severity.
_TIMINGS_WARN_PCT = 0.25


def _wall_split_text(stats: dict) -> str:
    """``execution X, queue Y`` for the current run's wall time, empty without the split."""
    if stats["wall_execution"] is None:
        return ""
    return f"execution {fmt_dur(stats['wall_execution'])}, queue {fmt_dur(stats['wall_queue'])}"


def _wall_verdict(stats: dict) -> tuple[str, str]:
    """(severity, sentence) comparing this run's wall time with the baseline's.

    Wall time warns past ``_TIMINGS_WARN_PCT``, as before queue was split
    out, unless the estimated wall time without queue grew less: then the
    slowdown is runner queue, which mostly measures runner capacity, not the
    PR. The estimate is never the only reason to warn, so it can only
    silence a wall-time warning, never add one. A PR that itself adds queue
    (more matrix jobs, a scarcer runner label) shows in the queue figures.
    """
    wall, bl_wall = stats["wall"], stats["bl_wall"] or 0
    split = _wall_split_text(stats)
    if bl_wall <= 0:
        return "debug", f"Wall time {fmt_dur(wall)}" + (f": {split}." if split else ".")
    grew = (wall - bl_wall) / bl_wall
    text = f"Wall time {fmt_dur(wall)} vs {fmt_dur(bl_wall)} ({grew * 100:+.1f}%)"
    no_queue, bl_no_queue = stats["wall_without_queue"], stats["bl_wall_without_queue"]
    if no_queue is None or not bl_no_queue:
        return ("warning" if grew > _TIMINGS_WARN_PCT else "debug"), text + (f": {split}." if split else ".")
    estimate_grew = (no_queue - bl_no_queue) / bl_no_queue
    text += (f": execution {fmt_dur(stats['wall_execution'])} vs {fmt_dur(stats['bl_wall_execution'])},"
             f" queue {fmt_dur(stats['wall_queue'])} vs {fmt_dur(stats['bl_wall_queue'])}."
             f" Without queue ≈{fmt_dur(no_queue)} vs ≈{fmt_dur(bl_no_queue)} ({estimate_grew * 100:+.1f}%, estimated).")
    return ("warning" if min(grew, estimate_grew) > _TIMINGS_WARN_PCT else "debug"), text


def generate_review_status(
    timings: dict, baseline: dict | None, report_url: str | None = None
) -> list[dict]:
    """Produce a review_status JSON array for the CI timings review section.

    Returns a list with one ``{source, results: [...]}`` entry. The
    result kind is ``"debug"`` or ``"warning"`` (timings is never error —
    it's an observability job). *summary* is a single short line suitable
    for the PR comment. *detail* has the per-job deltas as a markdown
    fragment.
    """
    stats = compute_stats(timings, baseline)

    if baseline is None:
        severity = "debug"
        split = _wall_split_text(stats)
        summary = f"Wall time {fmt_dur(stats['wall'])} ({split + '; ' if split else ''}no baseline yet)."
    else:
        severity, wall_str = _wall_verdict(stats)
        if stats["slower"]:
            wall_str += f" {stats['slower']} job(s) slower,"
        if stats["faster"]:
            wall_str += f" {stats['faster']} faster,"
        if stats["unchanged"]:
            wall_str += f" {stats['unchanged']} unchanged."
        summary = wall_str

    # Per-job delta detail (top 5 by absolute change)
    detail_lines: list[str] = []
    if baseline:
        bl_map = {j["name"]: j for j in baseline.get("jobs", [])}
        deltas: list[tuple[float, str, str]] = []
        for j in timings.get("jobs", []):
            if is_skipped(j):
                continue
            bl = bl_map.get(j["name"])
            if not bl or is_skipped(bl):
                continue
            cur = j.get("duration_s") or 0
            bl_d = bl.get("duration_s") or 0
            diff = cur - bl_d
            if abs(diff) < 1.0:
                continue
            deltas.append((abs(diff), j["name"], f"{diff:+.1f}s"))
        deltas.sort(reverse=True)
        for _, name, delta_str in deltas[:5]:
            detail_lines.append(f"- {name}: {delta_str}")

    result: dict = {
        "kind": severity,
        "title": "CI timings",
        "summary": summary,
        "detail": "\n".join(detail_lines),
    }
    if report_url:
        result["link"] = report_url
        result["link_label"] = "View report"

    return [{"source": "ci timing", "results": [result]}] + cache_review_status(timings, baseline, report_url)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def expect_env(var: str) -> str:
    val = os.environ.get(var)
    if not val:
        raise ValueError(f"missing environment variable {var}")
    return val

def main():
    parser = argparse.ArgumentParser(description="Collect CI timings and generate HTML report")
    parser.add_argument("--from-json", help="Read timings from JSON instead of API")
    parser.add_argument("--baseline", default="ci-timings-baseline.json",
                        help="Baseline JSON path (default: ci-timings-baseline.json)")
    parser.add_argument("--output", default="ci-timings-report.html",
                        help="HTML output path (default: ci-timings-report.html)")
    parser.add_argument("--json-out", default="ci-timings.json",
                        help="JSON output path (default: ci-timings.json)")
    parser.add_argument("--summary-out", default="ci-timings-summary.md",
                        help="Markdown summary output path (default: ci-timings-summary.md)")
    parser.add_argument("--review-status-out", default="",
                        help="If set, write a review-status JSON for the unified PR comment.")
    parser.add_argument("--own-job-last-step", default="",
                        help="Name of the last step of the job this report runs in that is not report work; "
                             "the job's timing ends there.")
    parser.add_argument("--review-status-only", action="store_true",
                        help="Write review status from existing timings without regenerating the report.")
    args = parser.parse_args()

    # Collect or load timings
    if args.from_json:
        with open(args.from_json, encoding="utf-8-sig") as f:
            timings = json.load(f)
    else:
        repo = expect_env("GITHUB_REPOSITORY")
        run_id = expect_env("GITHUB_RUN_ID")
        head_sha = expect_env("GITHUB_SHA")
        try:
            # A missing token (e.g. an empty PAT on a fork PR, where repo
            # secrets are unavailable) is a degraded run, not a hard error:
            # route it through the same soft-fail path so this advisory job
            # never reddens the PR.
            token = os.environ.get("GITHUB_TOKEN")
            if not token:
                raise TimingsUnavailable("GITHUB_TOKEN is empty")
            timings = collect_timings(token, repo, run_id, head_sha,
                                      current_runner=os.environ.get("RUNNER_NAME", ""),
                                      last_step=args.own_job_last_step)
        except TimingsUnavailable as e:
            # Observability job: a missing report must never redden the PR.
            # Emit a degraded summary + placeholder artifact and exit 0.
            msg = f"CI timing data unavailable this run: {e}"
            print(msg, file=sys.stderr)
            with open(args.summary_out, "a", encoding="utf-8") as f:
                f.write(f"\n> ⚠️ {msg}\n")
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(f"<html><body><p>{escape(msg)}</p></body></html>\n")
            # No JSON on purpose: an empty timings file must never be cached
            # as the main baseline.
            sys.exit(0)

    # Save JSON
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print(f"Saved timings to {args.json_out} ({len(timings.get('jobs', []))} jobs)")

    # Load baseline
    baseline = None
    if os.path.exists(args.baseline):
        with open(args.baseline, encoding="utf-8-sig") as f:
            baseline = json.load(f)
        print(f"Loaded baseline from {args.baseline}")
    else:
        print(f"No baseline file at {args.baseline} — generating current-only report")

    if args.review_status_only:
        if not args.review_status_out:
            parser.error("--review-status-only requires --review-status-out")
        report_url = os.environ.get("CI_TIMINGS_REPORT_URL", "")
        statuses = generate_review_status(timings, baseline, report_url)
        with open(args.review_status_out, "w", encoding="utf-8") as f:
            f.write(f"review_status={json.dumps(statuses)}\n")
        print(f"Wrote review status to {args.review_status_out}")
        return

    # Generate HTML
    html = generate_html(timings, baseline)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated HTML report: {args.output}")

    # Write summary
    summary = generate_summary(timings, baseline)
    with open(args.summary_out, "a", encoding="utf-8") as f:
        f.write(summary)
        print(f"Wrote summary to {args.summary_out}")

    # Write review status for the unified PR comment.
    # The output goes to GITHUB_OUTPUT (or a file with the same key=value
    # format) so the ci-timings job can expose it as a workflow_call output.
    if args.review_status_out:
        report_url = os.environ.get("CI_TIMINGS_REPORT_URL", "")
        statuses = generate_review_status(timings, baseline, report_url)
        json_str = json.dumps(statuses)
        with open(args.review_status_out, "a", encoding="utf-8") as f:
            f.write(f"review_status={json_str}\n")
        print(f"Wrote review status to {args.review_status_out}")


if __name__ == "__main__":
    main()
