"""One active preview per pull request: may this admitted ``/preview`` run proceed?

The ``admit`` job runs right after ``auth`` in a job-level concurrency group per PR, so the
decisions of one PR are made one at a time. Its own conclusion is the admission marker other runs
look for: ``success`` only for "proceed"; "busy" and "unavailable" exit 1.

A run B is the active admitted run of PR N, seen from this run S, when all of: (a) B is not S;
(b) B is unfinished; (c) B's event is ``issue_comment`` — runs of PR-modified copies of the
workflow (other events) can carry any title and job names, ``issue_comment`` always runs the
default-branch file; (d) B's title is ``RUN_NAME_FORMAT`` for N; (e) B is on attempt 1; (f) B's
attempt-1 jobs hold exactly one ``ADMIT_JOB_FORMAT`` job for N, completed with ``success``;
(g) a re-read of B immediately before deciding still shows (b) and (e). While this run holds the
PR's admit group no other admit of the PR can be running, so another run's admit job listed as
running (or in a state GitHub does not document) is a stale or inconsistent view: unavailable.
The same holds for a comment run listed, or a candidate re-read, in a run status outside the six
GitHub documents: it is neither finished nor unfinished, so the check cannot decide.

Before trusting the list, the check requires it to show S itself, titled for N on attempt 1 with
its own admit job in progress (a self-check on every request). Anything it cannot establish —
an HTTP error, a malformed answer, a run or job list that is not its ``total_count``, a bound
exceeded, the deadline passed — is "unavailable", never "proceed". Only ``GET`` requests are
made, through the injected ``Fetch``.

No text from an API answer is ever printed or written: the per-run diagnostic lines and the
error detail carry only validated ints, module constants and enum words that matched the
documented set exactly (anything else prints as ``invalid``).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from scripts.ci.docker_preview.comments import (
    MAX_JSON_INT,
    REPOSITORY,
    RERUN_MESSAGE,
    append_to,
    parse_id,
    parse_pr,
    refuse,
    run_url,
)
from scripts.ci.docker_preview.github import Fetch

RUN_NAME_FORMAT = "Docker preview PR #{pr}"
ADMIT_JOB_FORMAT = "Admit PR #{pr}"
WORKFLOW_FILE = "docker-preview.yml"
# Every unfinished status the run list can be filtered by, in the order they are read.
UNFINISHED = ("in_progress", "queued", "waiting", "pending", "requested")
RUN_STATUSES = (*UNFINISHED, "completed")
JOB_WAITING = ("queued", "waiting", "pending", "requested")
JOB_STATUSES = (*JOB_WAITING, "in_progress", "completed")
CONCLUSIONS = ("success", "failure", "neutral", "cancelled", "skipped", "timed_out", "action_required", "stale")
PER_PAGE = 100
MAX_PAGES = 3
MAX_LISTED = 300  # unfinished runs per status
MAX_CANDIDATES = 30  # each costs a jobs request on the repository's shared GITHUB_TOKEN budget
MAX_JOBS = 100
DEADLINE_SECONDS = 120.0

_API = f"/repos/{REPOSITORY}/actions"
_LIST = f"{_API}/workflows/{WORKFLOW_FILE}/runs?event=issue_comment&status={{status}}&per_page={PER_PAGE}&page={{page}}"
_JOBS = f"{_API}/runs/{{run_id}}/attempts/1/jobs?per_page={MAX_JOBS}"
_RUN = f"{_API}/runs/{{run_id}}"


@dataclass(frozen=True)
class Decision:
    kind: Literal["proceed", "busy", "unavailable"]
    active_run_id: int | None = None
    detail: str = ""
    examined: tuple[str, ...] = ()  # one diagnostic line per listed run other than this one


class _Unavailable(Exception):
    """The check could not be made; the message is for maintainers (never a PR comment)."""


@dataclass(frozen=True)
class _Run:
    id: int
    status: str
    event: str
    display_title: str
    run_attempt: int


@dataclass(frozen=True)
class _Job:
    name: str
    status: str
    conclusion: Any


@dataclass
class _Seen:
    """What the check saw, for the diagnostic lines: runs by id (re-read state replaces the
    listed one) and the admit job of each candidate whose jobs were fetched (None: none)."""

    runs: dict[int, _Run] = field(default_factory=dict)
    admit_jobs: dict[int, _Job | None] = field(default_factory=dict)

    def lines(self, own_id: int) -> tuple[str, ...]:
        return tuple(self._line(run) for run_id, run in sorted(self.runs.items()) if run_id != own_id)

    def _line(self, run: _Run) -> str:
        if run.id not in self.admit_jobs:
            admit = "-"
        elif (job := self.admit_jobs[run.id]) is None:
            admit = "absent"
        else:
            conclusion = "-" if job.conclusion is None else _word(job.conclusion, CONCLUSIONS)
            admit = f"{_word(job.status, JOB_STATUSES)}/{conclusion}"
        return (f"candidate run {run.id}: attempt {run.run_attempt}, run status {_word(run.status, RUN_STATUSES)}, "
                f"admit job {admit}")


def _word(value: Any, allowed: tuple[str, ...]) -> str:
    return value if isinstance(value, str) and value in allowed else "invalid"


class _Api:
    """GETs under one deadline for the whole check; anything but HTTP 200 is unavailable."""

    def __init__(self, fetch: Fetch, clock: Callable[[], float]):
        self._fetch = fetch
        self._clock = clock
        self._deadline = clock() + DEADLINE_SECONDS

    def get(self, path: str) -> Any:
        if self._clock() > self._deadline:
            raise _Unavailable(f"deadline of {DEADLINE_SECONDS:.0f} s passed before GET {path}")
        status, data = self._fetch("GET", path, None)
        if status != 200:
            raise _Unavailable(f"GET {path}: HTTP {status}")
        return data


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _run(item: Any, where: str) -> _Run:
    if not isinstance(item, dict):
        raise _Unavailable(f"{where}: a run is not an object")
    if not _positive(item.get("id")) or not _positive(item.get("run_attempt")):
        raise _Unavailable(f"{where}: a run has no valid id or run_attempt")
    if item["id"] > MAX_JSON_INT:  # the bound every run id output or link must keep
        raise _Unavailable(f"{where}: a run id is above 2^53 - 1")
    if not all(isinstance(item.get(key), str) for key in ("status", "event", "display_title")):
        raise _Unavailable(f"{where}: a run has no valid status, event or display_title")
    return _Run(item["id"], item["status"], item["event"], item["display_title"], item["run_attempt"])


def _unfinished_runs(api: _Api, runs: dict[int, _Run]) -> None:
    """Fill ``runs`` with every unfinished ``issue_comment`` run of this workflow, by id; the
    first listing wins. A status whose pages hold more distinct runs than its ``total_count``, or
    fewer once a short page ends them or the last allowed page is full, cannot have been read
    whole."""
    for status in UNFINISHED:
        read: set[int] = set()
        for page in range(1, MAX_PAGES + 1):
            path = _LIST.format(status=status, page=page)
            data = api.get(path)
            if not isinstance(data, dict) or not _count(data.get("total_count")) \
                    or not isinstance(data.get("workflow_runs"), list):
                raise _Unavailable(f"GET {path}: not a run list")
            if data["total_count"] > MAX_LISTED:
                raise _Unavailable(f"more than {MAX_LISTED} runs are {status}")
            batch = [_run(item, path) for item in data["workflow_runs"]]
            read.update(run.id for run in batch)
            if len(read) > data["total_count"]:
                raise _Unavailable(f"GET {path}: more {status} runs listed than its total_count")
            for run in batch:
                runs.setdefault(run.id, run)
            if len(batch) < PER_PAGE:
                if data["total_count"] > len(read):
                    raise _Unavailable(f"GET {path}: a short last page, fewer {status} runs than its total_count")
                break
        else:
            if data["total_count"] > len(read):
                raise _Unavailable(f"GET {path}: a full last page, fewer {status} runs than its total_count")


def _admit_job(api: _Api, run_id: int, pr: int) -> _Job | None:
    """The one admit job of PR ``pr`` among run ``run_id``'s attempt-1 jobs, or None. The list must
    hold exactly ``total_count`` jobs: a job left out may be the admit job."""
    path = _JOBS.format(run_id=run_id)
    data = api.get(path)
    if not isinstance(data, dict) or not _count(data.get("total_count")) or not isinstance(data.get("jobs"), list):
        raise _Unavailable(f"GET {path}: not a job list")
    if data["total_count"] > MAX_JOBS:
        raise _Unavailable(f"run {run_id} has more than {MAX_JOBS} jobs")
    if len(data["jobs"]) != data["total_count"]:
        raise _Unavailable(f"GET {path}: {len(data['jobs'])} jobs listed, not its total_count")
    jobs = []
    for item in data["jobs"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("status"), str):
            raise _Unavailable(f"GET {path}: a job has no valid name or status")
        jobs.append(_Job(item["name"], item["status"], item.get("conclusion")))
    name = ADMIT_JOB_FORMAT.format(pr=pr)
    admits = [job for job in jobs if job.name == name]
    if len(admits) > 1:
        raise _Unavailable(f"run {run_id} has {len(admits)} admit jobs")
    return admits[0] if admits else None


def _self_check(api: _Api, own: _Run | None, pr: int) -> None:
    """The list must show this run as GitHub should: proof it is current and that the run
    title and job names arrive evaluated. Otherwise nothing it says can be trusted."""
    if own is None:
        raise _Unavailable("self-check: the run list does not show this run")
    if own.display_title != RUN_NAME_FORMAT.format(pr=pr) or own.run_attempt != 1:
        raise _Unavailable("self-check: this run is listed with another title or attempt")
    job = _admit_job(api, own.id, pr)
    if job is None or job.status != "in_progress":
        raise _Unavailable("self-check: this run's admit job is not listed as in progress")


def _documented_statuses(runs: Mapping[int, _Run]) -> None:
    """A comment run listed in a status GitHub does not document is a malformed answer, not a
    finished run. Runs of other events are PR-modified copies of the workflow (see (c)): ignored."""
    for run in runs.values():
        if run.event == "issue_comment" and run.status not in RUN_STATUSES:
            raise _Unavailable(f"run {run.id} is listed with a run status GitHub does not document")


def _candidate(run: _Run, pr: int, run_id: int) -> bool:
    return (run.id != run_id  # (a)
            and run.status in UNFINISHED  # (b)
            and run.event == "issue_comment"  # (c)
            and run.display_title == RUN_NAME_FORMAT.format(pr=pr)  # (d)
            and run.run_attempt == 1)  # (e)


def _admitted(api: _Api, run_id: int, pr: int, seen: _Seen) -> bool:
    job = _admit_job(api, run_id, pr)  # (f)
    seen.admit_jobs[run_id] = job
    if job is None or job.status in JOB_WAITING:
        return False
    if job.status != "completed":
        raise _Unavailable(f"run {run_id}: its admit job is listed as running or in an unknown state")
    if not isinstance(job.conclusion, str):
        raise _Unavailable(f"run {run_id}: its admit job completed without a conclusion")
    return job.conclusion == "success"


def _still_active(api: _Api, run_id: int, seen: _Seen) -> bool:
    path = _RUN.format(run_id=run_id)
    latest = _run(api.get(path), path)  # (g)
    seen.runs[run_id] = latest
    return latest.status in UNFINISHED and latest.run_attempt == 1


def _decide(api: _Api, pr: int, run_id: int, seen: _Seen) -> Decision:
    _unfinished_runs(api, seen.runs)
    _self_check(api, seen.runs.get(run_id), pr)
    _documented_statuses(seen.runs)
    candidates = sorted((run for run in seen.runs.values() if _candidate(run, pr, run_id)), key=lambda run: run.id)
    if len(candidates) > MAX_CANDIDATES:
        raise _Unavailable(f"more than {MAX_CANDIDATES} unfinished runs of this PR")
    for run in candidates:
        if _admitted(api, run.id, pr, seen) and _still_active(api, run.id, seen):
            return Decision("busy", run.id, f"run {run.id} is the active preview of PR #{pr}")
        # Not active: a re-read (g) that left the run in an undocumented status is doubt, not "finished".
        if seen.runs[run.id].status not in RUN_STATUSES:
            raise _Unavailable(f"run {run.id} is re-read with a run status GitHub does not document")
    return Decision("proceed")


def decide(*, pr: int, run_id: int, fetch: Fetch, clock: Callable[[], float]) -> Decision:
    seen = _Seen()
    try:
        decision = _decide(_Api(fetch, clock), pr, run_id, seen)
    except _Unavailable as error:
        decision = Decision("unavailable", None, str(error))
    except Exception as error:  # health: allow BLE001 -- fail-closed boundary: any failure of the check is "unavailable", never "proceed"; no traceback, its text may carry API strings
        decision = Decision("unavailable", None, f"the check failed: {type(error).__name__}")
    return replace(decision, examined=seen.lines(run_id))


def main(env: Mapping[str, str], fetch: Fetch, clock: Callable[[], float]) -> int:
    """The ``admit`` step: outputs ``decision`` (and ``active-run-id`` when busy); exit 0 only
    for "proceed"."""
    title = "Preview admission refused"
    if env.get("GITHUB_RUN_ATTEMPT") != "1":
        return refuse(RERUN_MESSAGE, title)
    if env.get("GITHUB_REPOSITORY") != REPOSITORY:
        return refuse(f"GITHUB_REPOSITORY is not {REPOSITORY}", title)
    pr = parse_pr(env.get("PR"))
    run_id = parse_id(env.get("GITHUB_RUN_ID"))
    if pr is None or run_id is None:
        return refuse("PR or GITHUB_RUN_ID is not valid", title)
    if not env.get("GH_TOKEN"):
        return refuse("GH_TOKEN is empty", title)
    decision = decide(pr=pr, run_id=run_id, fetch=fetch, clock=clock)
    for line in decision.examined:
        print(line)
    if decision.kind == "proceed":
        append_to(env, "GITHUB_OUTPUT", "decision=proceed\n")
        return 0
    if decision.kind == "busy":
        append_to(env, "GITHUB_OUTPUT", f"decision=busy\nactive-run-id={decision.active_run_id}\n")
        print(f"::notice title=Preview ignored::another preview run for PR #{pr} is in progress: "
              f"{run_url(int(decision.active_run_id or 0))}")
        return 1
    append_to(env, "GITHUB_OUTPUT", "decision=unavailable\n")
    line = f"::error title=Preview not started::{decision.detail}"
    print(line)
    append_to(env, "GITHUB_STEP_SUMMARY", line + "\n")
    return 1
