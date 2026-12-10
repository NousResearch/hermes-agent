"""A recorded waiver: publish an attempt past a flaky TEST red once its run has finished.

``release.py waive`` checks the named jobs against the run's latest attempt, writes the
waiver as a permanent annotated tag on the attempt's commit, and reruns the run's failed
jobs. The acceptance and final gates read every waiver of their own run at gate time and
treat a waived test job's red as passed, so staging, publication and the final gate run;
the waived job reruns too, and its result no longer decides. ``publish`` puts one line per
waived job at the top of the published notes.

A waiver tag is ``waived-rc.<N>-vX.Y.Z-<k>`` (k counts from 1), peeled to the claim's
commit, and its message is one JSON record::

    {"schema": 1, "version": "X.Y.Z", "attempt": N, "attemptRef": "rc.N-vX.Y.Z",
     "runId": <Stable Release run>, "runAttempt": <its attempt when waived>,
     "jobs": {"<gate job>": ["<exact failed job name>", ...]},
     "reason": "...", "waivedBy": "<GitHub login>"}

Only executed test LEGS of the test callers in WAIVABLE can be waived. Builds, signing,
candidate staging, Docker build/tests/push and publication are not: their outputs are what
ships, and the Docker tests and the desktop smokes run inside build callers whose success the
staging and publish jobs require directly. Under a test caller, a leg is a job nothing else
waits on (scripts/releases/workflow_jobs.py reads that from the checkout's workflow graph): a
job another job needs, such as a planner, a matrix expander or a tag picker, is never
waivable, and a red one keeps the caller blocking, since a skipped or never-expanded matrix
tested nothing. An aggregator (a job that runs ``if: always()``, such as ``Source matrix
gate`` or ``All required checks pass``) is never named; its red is excused only while every
other red under the caller is a waived leg, at least one waived leg is red, and each coverage
group the caller declares (install-e2e: each OS's source legs) still has a leg that passed. A
waiver names every failed leg of each caller it covers, so the rerun of failed jobs cannot
bring a red into that caller that nobody read. Excusing a red caller needs positive evidence:
a red caller with no failed job listed under it, a job the workflow graph does not place, or
a job with a conclusion this module does not know, is never excused.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass

from scripts.releases import workflow_jobs
from scripts.releases.versioning import parse_attempt_ref, tag_record


@dataclass(frozen=True)
class Caller:
    """A waivable gate job (a stable-release.yml job id in WAIVABLE) and its coverage.

    ``name`` is the prefix GitHub gives its jobs (the caller's ``name:``, or its id).
    ``coverage`` fullmatches the part after ``"<name> / "`` of a source leg with a ``group``
    that must keep one passed leg, for each of ``groups``, whenever an aggregator's red is
    excused. Which jobs are legs and aggregators comes from the workflow graph.
    """

    name: str
    coverage: re.Pattern | None = None
    groups: frozenset[str] = frozenset()

    def local(self, job: str) -> str:
        return job.removeprefix(f"{self.name} / ")


WAIVABLE = {
    "ci": Caller("Full CI pipeline"),
    "nix": Caller("nix"),
    "pm-bundle": Caller("pm-bundle"),
    "termux-checks": Caller("termux-checks"),
    "windows-live": Caller("windows-live"),
    "install-e2e": Caller(
        "Install and update E2E",
        # The source gate requires executed coverage on every OS (install-e2e.yml source-gate).
        coverage=re.compile(r"(?P<group>linux|macos|windows): .+ / (?:install & update|e2e|Hermes-Setup\.dmg)"),
        groups=frozenset({"linux", "macos", "windows"})),
    "bootstrap-version": Caller("Bootstrap installer release identity"),
    "windows-packaged": Caller("Windows signed-package acceptance"),
    "macos-packaged-arm64": Caller("macOS arm64 signed-package acceptance"),
}
# Summary gates that only repeat an upstream red; a waiver never needs to name them.
GATES = frozenset({"All release acceptance checks pass", "All artifact publication succeeded",
                   "Stable release is green"})
# The final gate job: its success says every required job passed or was waived.
COMPLETE = "Stable release is green"
# A release run lists ~300-700 jobs. GitHub answered 100-job pages of one such run with
# HTTP 502 on every read while 50-job pages of the same listing came back whole.
# On repeated page failures we step down to smaller page sizes (25, then 10).
JOBS_PAGE_SIZE = 50
_JOBS_FALLBACK_PAGE_SIZES = (25, 10)
_JOBS_PAGE_RETRIES = 3
_JOBS_RETRY_DELAY_S = 2.0
# A timed-out job ends `cancelled`; a reusable-workflow caller reports either result.
FAILED = frozenset({"failure", "timed_out", "cancelled"})
_PASSED = frozenset({"success", "skipped", "neutral"})
_REF = re.compile(r"waived-(?P<attempt>rc\.[1-9][0-9]*-v[^/]+)-(?P<index>[1-9][0-9]*)")
_KEYS = {"schema", "version", "attempt", "attemptRef", "runId", "runAttempt", "jobs", "reason", "waivedBy"}


def waiver_ref(attempt_ref: str, index: int) -> str:
    return f"waived-{attempt_ref}-{index}"


def parse_waiver_ref(ref: str) -> tuple[str, int] | None:
    """``waived-rc.<N>-vX.Y.Z-<k>`` to ``(attempt ref, k)``, or None for anything else."""
    match = _REF.fullmatch(ref) if isinstance(ref, str) else None
    if match is None or parse_attempt_ref(match.group("attempt")) is None:
        return None
    return match.group("attempt"), int(match.group("index"))


def caller_of(job: str) -> str | None:
    """The waivable gate job that owns the run job named ``job``, or None."""
    return next((caller for caller in WAIVABLE if workflow_jobs.owns(caller, job)), None)


def _kind(job: str, listing: frozenset[str]) -> workflow_jobs.Kind | None:
    caller = caller_of(job)
    return None if caller is None else workflow_jobs.kind(caller, job, listing)


def leg_of(job: str, listing: frozenset[str]) -> str | None:
    """The waivable gate job whose executed test leg ``job`` is in the run listing ``listing``,
    or None (not waivable)."""
    return caller_of(job) if _kind(job, listing) is workflow_jobs.Kind.LEG else None


def excuse(caller: str, jobs: dict[str, str | None], waived: set[str]) -> str | None:
    """Why the red ``caller`` stays blocking with ``waived`` legs read as passed, or None.

    ``jobs`` is the run's latest attempt, ``{name: conclusion}``. The red is excused only on
    positive evidence: a failed job is listed under the caller, every one is a waived leg or
    an aggregator, a waived leg is among them, every job under it has a known conclusion, and
    when an aggregator is red, each coverage group still has a leg that passed.
    """
    shape, listing = WAIVABLE[caller], frozenset(jobs)
    mine = {name: result for name, result in jobs.items() if workflow_jobs.owns(caller, name)}
    unknown = sorted(name for name, result in mine.items() if result not in FAILED | _PASSED)
    if unknown:
        return f"jobs with no known conclusion: {'; '.join(unknown)}"
    failed = {name for name, result in mine.items() if result in FAILED}
    if not failed:
        return "no failed job is listed under it, so nothing shows what its red is"
    kinds = {name: _kind(name, listing) for name in failed}
    gates = {name for name, kind in kinds.items() if kind is workflow_jobs.Kind.AGGREGATOR}
    unread = sorted(name for name, kind in kinds.items()
                    if not ((kind is workflow_jobs.Kind.LEG and name in waived) or name in gates))
    if unread:
        return f"a red no waiver names: {'; '.join(unread)}"
    if not failed & waived:
        return f"only its aggregator is red ({'; '.join(sorted(failed))}); no waived leg explains it"
    if shape.coverage is not None and gates:
        passed = {match.group("group") for name, result in mine.items()
                  if result == "success" and (match := shape.coverage.fullmatch(shape.local(name)))}
        lost = sorted(shape.groups - passed)
        if lost:
            return f"no {', '.join(lost)} source leg passed, so its gate's coverage is gone"
    return None


def plan(jobs: list[dict], names: list[str]) -> dict[str, list[str]]:
    """``{gate job: [waived job names]}`` for ``names``, checked against the latest attempt's jobs."""
    if not names:
        raise ValueError("name at least one failed test leg to waive (--job)")
    conclusion = {str(job["name"]): job.get("conclusion") for job in jobs}
    listing = frozenset(conclusion)
    covered: dict[str, list[str]] = {}
    for name in dict.fromkeys(names):
        if name not in conclusion:
            raise ValueError(f"no job named {name!r} in the run's latest attempt; give the exact job name")
        if conclusion[name] not in FAILED:
            raise ValueError(f"{name!r} is {conclusion[name] or 'not finished'}; only a failed job can be waived")
        caller = leg_of(name, listing)
        if caller is None:
            raise ValueError(
                f"{name!r} is not a test leg and cannot be waived. Only executed test legs of the test "
                f"lanes ({', '.join(sorted(shape.name for shape in WAIVABLE.values()))}) can be: jobs "
                "nothing else waits on. Planners and other jobs a test needs, aggregators, builds, "
                "signing, staging, Docker and publication never can (an aggregator is excused with "
                "its legs). Fix it and rerun, or abandon the attempt.")
        covered.setdefault(caller, []).append(name)
    for caller, waived in covered.items():
        unnamed = sorted(name for name, result in conclusion.items()
                         if result in FAILED and leg_of(name, listing) == caller and name not in waived)
        if unnamed:
            raise ValueError(f"{WAIVABLE[caller].name} has other failed legs; waive them too or fix them: "
                             + "; ".join(unnamed))
        reason = excuse(caller, conclusion, set(waived))
        if reason is not None:
            raise ValueError(f"{WAIVABLE[caller].name} would still block: {reason}")
    return covered


def record(*, version: str, attempt: int, attempt_ref: str, run_id: int, run_attempt: int,
           jobs: dict[str, list[str]], reason: str, waived_by: str) -> dict:
    return validate({"schema": 1, "version": version, "attempt": attempt, "attemptRef": attempt_ref,
                     "runId": run_id, "runAttempt": run_attempt, "jobs": jobs,
                     "reason": reason, "waivedBy": waived_by}, attempt_ref=attempt_ref)


def _could_be_leg(caller: str, name: object) -> bool:
    """A record is read without its run's listing, so a name only has to be able to be a leg;
    the gates decide against the listing (``excuse``)."""
    return (isinstance(name, str) and caller_of(name) == caller
            and any(job.kind is workflow_jobs.Kind.LEG for job in workflow_jobs.readings(caller, name)))


def _valid_jobs(jobs: object) -> bool:
    return (isinstance(jobs, dict) and bool(jobs)
            and all(caller in WAIVABLE and isinstance(names, list) and names
                    and all(_could_be_leg(caller, name) for name in names)
                    for caller, names in jobs.items()))


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate(message: object, *, attempt_ref: str) -> dict:
    """A waiver record's exact shape, for the attempt it must belong to."""
    if (not isinstance(message, dict) or set(message) != _KEYS or message["schema"] != 1
            or (message["version"], message["attempt"]) != parse_attempt_ref(attempt_ref)
            or message["attemptRef"] != attempt_ref
            or not (_positive_int(message["runId"]) and _positive_int(message["runAttempt"]))
            or not (_text(message["reason"]) and _text(message["waivedBy"]))
            or not _valid_jobs(message["jobs"])):
        raise ValueError(f"waiver for {attempt_ref} is invalid")
    return message


def read(repository: str, claim_tag: str, commit: str, run) -> list[dict]:
    """Every waiver recorded on ``claim_tag``, read through the GitHub API, so the gate's checkout
    is left as it is. A waiver that is not an annotated tag on the claim's commit is refused."""
    prefix = f"waived-{claim_tag}-"
    refs = json.loads(run(["gh", "api", f"repos/{repository}/git/matching-refs/tags/{prefix}"]) or "[]")
    waivers = []
    for row in refs:
        name = row["ref"].removeprefix("refs/tags/")
        if (parse_waiver_ref(name) or ("", 0))[0] != claim_tag:
            continue
        if row["object"]["type"] != "tag":
            raise ValueError(f"{name} must be an annotated tag")
        tag = json.loads(run(["gh", "api", f"repos/{repository}/git/tags/{row['object']['sha']}"]))
        target = tag.get("object") or {}
        if tag.get("tag") != name or target.get("type") != "commit" or target.get("sha") != commit:
            raise ValueError(f"{name} does not point at {claim_tag}'s commit")
        waivers.append(validate(tag_record(tag["message"]), attempt_ref=claim_tag))
    return waivers


def _waived(waivers: list[dict], run_id: int) -> dict[str, set[str]]:
    """``{caller: waived leg names}`` over this run's waivers."""
    waived: dict[str, set[str]] = {}
    for entry in waivers:
        if entry["runId"] == run_id:
            for caller, names in entry["jobs"].items():
                waived.setdefault(caller, set()).update(names)
    return waived


def apply(needs: dict, waivers: list[dict], run_id: int,
          jobs: dict[str, str | None]) -> tuple[dict, list[str]]:
    """``needs`` with each waived red test caller of this run read as passed, and a line per waiver.

    ``jobs`` is the run's latest attempt, ``{name: conclusion}``. A caller's red is excused only
    as ``excuse`` allows: the rerun of failed jobs can turn a sibling leg red, a planner red
    means nothing ran, and a red nobody read or nobody can see is never waived.
    """
    waived = _waived(waivers, run_id)
    excused, notes = dict(needs), []
    for caller, names in waived.items():
        row = needs.get(caller)
        if caller not in WAIVABLE or not isinstance(row, dict) or row.get("result") not in FAILED:
            continue
        reason = excuse(caller, jobs, names)
        if reason is not None:
            notes.append(f"{caller}: NOT waived, {reason}")
            continue
        excused[caller] = {**row, "result": "success"}
        notes.extend(f"{caller}: {row['result']} waived ({'; '.join(entry['jobs'][caller])}): "
                     f"{entry['reason']}, waived by {entry['waivedBy']}"
                     for entry in waivers if entry["runId"] == run_id and caller in entry["jobs"])
    return excused, notes


def latest_jobs(repository: str, run_id: int | str, run, *, sleep=time.sleep) -> dict[str, str | None]:
    """``{job name: conclusion}`` for every job of the run's latest attempt.

    Starts at ``JOBS_PAGE_SIZE`` (50) and steps down through smaller page sizes
    (25, then 10) on transient GitHub HTTP 502/5xx failures.
    """
    page_sizes = (JOBS_PAGE_SIZE, *(size for size in _JOBS_FALLBACK_PAGE_SIZES if size < JOBS_PAGE_SIZE))
    for attempt, page_size in enumerate(page_sizes, start=1):
        try:
            rows = run([
                "gh", "api", "--paginate",
                f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page={page_size}",
                "--jq", ".jobs[] | [.name, .conclusion] | @json",
            ])
            return {name: result for name, result in map(json.loads, (rows or "").splitlines())}
        except subprocess.CalledProcessError:
            if attempt >= len(page_sizes):
                raise
            sleep(_JOBS_RETRY_DELAY_S * attempt)
    raise AssertionError("unreachable")


def _fetch_jobs_page(repository: str, run_id: int | str, page: int, per_page: int, run, sleep) -> list[dict]:
    endpoint = f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page={per_page}&page={page}"
    for attempt in range(1, _JOBS_PAGE_RETRIES + 1):
        try:
            payload = json.loads(run(["gh", "api", endpoint]))
        except subprocess.CalledProcessError:
            if attempt >= _JOBS_PAGE_RETRIES:
                raise
            sleep(_JOBS_RETRY_DELAY_S * attempt)
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
            raise ValueError("GitHub workflow run jobs response is invalid")
        return payload["jobs"]
    raise AssertionError("unreachable")


def latest_job_details(repository: str, run_id: int | str, run, *,
                       per_page: int = JOBS_PAGE_SIZE, sleep=time.sleep) -> list[dict]:
    """Full job records for every job of the run's latest attempt, fetched page by page.

    Explicit pagination retries individual pages on transient GitHub HTTP 502/5xx errors
    without restarting earlier pages; if one page exhausts retries at ``per_page``, pagination
    restarts at smaller page sizes (25, then 10) so giant step-heavy pages stay under
    GitHub's backend gateway timeout.
    """
    sizes = (per_page, *(size for size in _JOBS_FALLBACK_PAGE_SIZES if size < per_page))
    for index, size in enumerate(sizes):
        jobs: list[dict] = []
        seen_ids: set[int] = set()
        page = 1
        try:
            while True:
                batch = _fetch_jobs_page(repository, run_id, page, size, run, sleep)
                for row in batch:
                    if not isinstance(row, dict):
                        raise ValueError("GitHub workflow run job entry is invalid")
                    job_id = row.get("id")
                    if isinstance(job_id, int):
                        if job_id in seen_ids:
                            continue
                        seen_ids.add(job_id)
                    jobs.append(row)
                if len(batch) < size:
                    return jobs
                page += 1
        except subprocess.CalledProcessError:
            if index + 1 >= len(sizes):
                raise
    raise AssertionError("unreachable")


def waived_green(jobs: dict[str, str | None], waivers: list[dict], run_id: int) -> bool:
    """A finished red run that is green but for waived tests.

    The final gate passed in the latest attempt, at least one of that attempt's jobs did not
    pass, and every one that did not belongs to a test caller ``excuse`` clears with this run's
    waivers. The workflow run still concludes ``failure`` when a waived leg fails its rerun, so
    publication asks this instead. A red summary gate or a red outside the test callers keeps
    the run red, and so does a listing that shows no red at all: nothing explains the failure.
    """
    waived = _waived(waivers, run_id)
    red = {name for name, result in jobs.items() if result not in _PASSED}
    callers = {caller_of(name) for name in red}
    return (bool(waived) and bool(red) and jobs.get(COMPLETE) == "success" and None not in callers
            and all(excuse(caller, jobs, waived.get(caller, set())) is None for caller in callers))


def release_note(waivers: list[dict]) -> str:
    """The lines the published notes open with; empty when nothing was waived."""
    lines = [f"> Published with waived test: `{name}` ({waiver['reason']}, waived by @{waiver['waivedBy']})"
             for waiver in waivers for names in waiver["jobs"].values() for name in names]
    return "\n".join(["> [!NOTE]", *lines]) if lines else ""
