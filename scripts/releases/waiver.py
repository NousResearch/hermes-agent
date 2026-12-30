"""Waivers: a stable attempt is publishable past a red TEST leg, never past a red build.

A failed executed test leg is AUTO-WAIVED inside its own run: the acceptance and final gates
read the run's job listing and treat a red test caller as passed when every red under it is a
test leg or an aggregator of them (``auto_waive``). Nothing is pushed and nothing reruns; the
gate writes a failure report (scripts/releases/failure_report.py) and the run is "green with N
auto-waived". The human decision moves to publication: ``release.py publish`` prints the
report and refuses without ``--accept-waived``, and the sequencer never autopublishes or
flushes an attempt that has auto-waived legs (sequencer.plan). Auto-waiving never empties a
platform's update coverage (``emptied``): while every leg of one platform's update path
failed (every Windows signed-package leg, or every install-e2e Windows leg), the caller is
BLOCKING. A person's ``release.py waive`` passes a signed-package caller; install-e2e's source
gate needs a passed leg per OS, so its emptied platform passes only by rerunning the legs. A group with no leg that ran at
all is named in the report instead (``lost_coverage``).

The manual record below predates auto-waiving and is still read: a leg a manual waiver names
is not counted as auto-waived (an admin already decided), so it needs no ``--accept-waived``.

``release.py waive`` checks the named jobs against the run's latest attempt, writes the
waiver as a permanent annotated tag on the attempt's commit, and reruns the run's failed
jobs. The acceptance and final gates read every waiver of their own run at gate time and
treat a waived test job's red as passed, so staging, publication and the final gate run;
the waived job reruns too, and its result no longer decides. ``publish`` puts one line per
waived job at the bottom of the published notes (never the top).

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
from enum import Enum

from scripts.releases import lanes, workflow_jobs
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
# The stable gate that passes once every job whose output ships passed (builds, signing,
# staging, smokes, Docker, the versioned bundle publish) while the test callers still run.
PUBLISHABLE = "Stable release is publishable"
# Summary gates that only repeat an upstream red; a waiver never needs to name them.
GATES = frozenset({"All release acceptance checks pass", "All artifact publication succeeded",
                   "Stable release is green", PUBLISHABLE})
# The final gate job: its success says every required job passed or was waived.
COMPLETE = "Stable release is green"
# A release run lists ~300-700 jobs. GitHub answered 100-job pages of one such run with
# HTTP 502 on every read while 50-job pages of the same listing came back whole.
JOBS_PAGE_SIZE = 50
# A red job whose first failed step is a setup step (failure_report.conclusions): it never
# reached its own work, so a test leg read this way never ran its tests and is no auto-waivable red.
SETUP_FAILED = "setup_failure"
# A timed-out job ends `cancelled`; a reusable-workflow caller reports either result.
FAILED = frozenset({"failure", "timed_out", "cancelled", SETUP_FAILED})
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


def advisory(job: str, listing: frozenset[str]) -> bool:
    """Whether ``job`` is a best-effort job under a test caller (workflow_jobs.Kind.ADVISORY):
    its red fails nothing, so it is neither a test red nor a reason to block."""
    return _kind(job, listing) is workflow_jobs.Kind.ADVISORY


def _reds(jobs: dict[str, str | None]) -> dict[str, str | None]:
    """``jobs`` with every advisory red read as passed."""
    listing = frozenset(jobs)
    return {name: ("success" if result in FAILED and advisory(name, listing) else result)
            for name, result in jobs.items()}


def leg_of(job: str, listing: frozenset[str]) -> str | None:
    """The waivable gate job whose executed test leg ``job`` is in the run listing ``listing``,
    or None (not waivable)."""
    return caller_of(job) if _kind(job, listing) is workflow_jobs.Kind.LEG else None


def excuse(caller: str, jobs: dict[str, str | None], waived: set[str], *, coverage: bool = True) -> str | None:
    """Why the red ``caller`` stays blocking with ``waived`` legs read as passed, or None.

    ``jobs`` is the run's latest attempt, ``{name: conclusion}``. The red is excused only on
    positive evidence: a failed job is listed under the caller, every one is a waived leg or
    an aggregator, a waived leg is among them, every job under it has a known conclusion, and
    when an aggregator is red, each coverage group still has a leg that passed.
    """
    listing = frozenset(jobs)
    jobs = _reds(jobs)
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
    lost = lost_coverage(caller, jobs) if coverage and gates else ()
    if lost:
        return f"no {', '.join(lost)} source leg passed, so its gate's coverage is gone"
    return None


def _platform(caller: str) -> str | None:
    """The desktop platform lane a signed-package upgrade caller tests (lanes.JOB_LANES), or None."""
    needs = lanes.JOB_LANES.get(caller, frozenset())
    return next(iter(needs & set(lanes.DESKTOP)), None) if "upgrade" in needs else None


def _group(caller: str, name: str) -> str | None:
    """The update coverage group the run job ``name`` of ``caller`` tests, or None."""
    shape = WAIVABLE[caller]
    if shape.coverage is None:
        return _platform(caller)
    match = shape.coverage.fullmatch(shape.local(name))
    return match.group("group") if match else None


def emptied(caller: str, jobs: dict[str, str | None]) -> tuple[str, ...]:
    """The coverage groups of ``caller`` (install-e2e: each OS; a signed-package caller: its
    platform) that ran a leg and passed none: auto-waiving them would ship an update path
    nothing tested (owner rule: a timeout is waivable while one leg of the platform passed)."""
    listing = frozenset(jobs)
    ran: dict[str, bool] = {}
    for name, result in jobs.items():
        group = _group(caller, name) if leg_of(name, listing) == caller else None
        if group is not None and result in FAILED | {"success"}:
            ran[group] = ran.get(group, False) or result == "success"
    return tuple(sorted(group for group, passed in ran.items() if not passed))


def lost_coverage(caller: str, jobs: dict[str, str | None]) -> tuple[str, ...]:
    """The coverage groups of ``caller`` with no passed leg in ``jobs`` (empty when it declares none)."""
    shape = WAIVABLE[caller]
    if shape.coverage is None:
        return ()
    passed = {match.group("group") for name, result in jobs.items()
              if result == "success" and workflow_jobs.owns(caller, name)
              and (match := shape.coverage.fullmatch(shape.local(name)))}
    return tuple(sorted(shape.groups - passed))


@dataclass(frozen=True)
class Auto:
    """A red test caller the run's own listing excuses: its failed legs and lost coverage groups."""

    caller: str
    legs: tuple[str, ...]
    lost: tuple[str, ...]


def failed_legs(caller: str, jobs: dict[str, str | None]) -> tuple[str, ...]:
    listing = frozenset(jobs)
    return tuple(sorted(name for name, result in jobs.items()
                        if result in FAILED and leg_of(name, listing) == caller))


def auto_waive(jobs: dict[str, str | None]) -> tuple[dict[str, Auto], dict[str, str]]:
    """Every test caller with a red under it in ``jobs`` (the run's latest attempt): ``Auto``
    when each red under it is an executed test leg or an aggregator of them, else why it blocks.

    A planner, setup or matrix job another job needs, a job the workflow graph cannot place, or
    a red with no listed failed job keeps its caller blocking (``excuse``): those mean the tests
    never ran, not that one failed. So does a leg that failed in its own setup (``SETUP_FAILED``),
    and a platform whose every update leg failed (``emptied``). A person can still waive such a
    leg by name (``release.py waive``).
    """
    excused, blocking = {}, {}
    reds, listing = _reds(jobs), frozenset(jobs)
    for caller, shape in WAIVABLE.items():
        if not any(result in FAILED and workflow_jobs.owns(caller, name) for name, result in reds.items()):
            continue
        unrun = sorted(name for name, result in reds.items()
                       if result == SETUP_FAILED and leg_of(name, listing) == caller)
        legs = failed_legs(caller, jobs)
        reason = (f"a setup step failed, so these legs never ran their tests: {'; '.join(unrun)}" if unrun
                  else excuse(caller, jobs, set(legs), coverage=False))
        gone = emptied(caller, jobs) if reason is None else ()
        if gone:
            reason = f"every {', '.join(gone)} leg failed, so no {', '.join(gone)} update path passed; " + (
                # Its aggregator needs a passed leg per group, so a manual waiver is refused too (``excuse``).
                "nothing waives an emptied platform here: rerun its failed legs"
                if shape.coverage is not None else
                "auto-waive never empties a platform: fix it, or waive it by name (release.py waive)")
        if reason is None:
            excused[caller] = Auto(caller, legs, lost_coverage(caller, jobs))
        else:
            blocking[caller] = reason
    return excused, blocking


def auto_waived(jobs: dict[str, str | None], waivers: list[dict], run_id: int) -> list[str]:
    """The auto-waived legs no manual waiver of this run names: what publication must accept."""
    decided = set().union(*named(waivers, run_id).values())
    excused, _blocking = auto_waive(jobs)
    return sorted(leg for auto in excused.values() for leg in auto.legs if leg not in decided)


class Verdict(Enum):
    """How the release policy treats one red job; failure_report owns the display text."""

    ADVISORY = "advisory"        # a best-effort job under a test caller (``advisory``): fails nothing
    MANUAL = "manual"            # a manual waiver of this run names it
    AUTO_LEG = "auto_leg"        # an executed test leg, auto-waived
    AGGREGATOR = "aggregator"    # an aggregator whose caller's reds are all auto-waived legs
    BLOCKING = "blocking"        # nothing excuses it: the run does not publish
    PENDING_TEST = "pending_test"    # under a test caller that is still running
    PENDING_OTHER = "pending_other"  # outside the publishable set, in a run still running


@dataclass(frozen=True)
class Ruling:
    """One red job's ``verdict``, and for a BLOCKING one under a test caller why it blocks."""

    verdict: Verdict
    why: str = ""


def verdicts(jobs: dict[str, str | None], waivers: list[dict], run_id: int) -> dict[str, Ruling]:
    """``{red job: Ruling}`` for every red job of a finished run but the summary gates."""
    automatic, blocking = auto_waive(jobs)
    manual = set().union(*named(waivers, run_id).values())
    auto = {leg for found in automatic.values() for leg in found.legs}
    out = {}
    listing = frozenset(jobs)
    for name, result in jobs.items():
        if result not in FAILED or name in GATES:
            continue
        caller = caller_of(name)
        if caller is not None and advisory(name, listing):
            out[name] = Ruling(Verdict.ADVISORY)
        elif name in manual:
            out[name] = Ruling(Verdict.MANUAL)
        elif name in auto:
            out[name] = Ruling(Verdict.AUTO_LEG)
        elif caller in automatic:
            out[name] = Ruling(Verdict.AGGREGATOR)
        else:
            out[name] = Ruling(Verdict.BLOCKING, blocking.get(caller, ""))
    return out


def pending_verdicts(jobs: dict[str, str | None]) -> dict[str, Ruling]:
    """``{red job: Ruling}`` for a run still in progress, gates excluded: a caller still
    running cannot be judged by ``auto_waive`` (it needs every conclusion)."""
    listing = frozenset(jobs)
    return {name: Ruling((Verdict.ADVISORY if advisory(name, listing) else Verdict.PENDING_TEST)
                         if caller_of(name) else Verdict.PENDING_OTHER)
            for name, result in jobs.items() if result in FAILED and name not in GATES}


def failed_tests(jobs: dict[str, str | None]) -> list[str]:
    """The red jobs under a test caller in a listing still in progress, gates excluded.

    While a caller still runs nothing can show its red is only test legs (``excuse`` needs
    every conclusion), so each red job under one is listed for the human to accept."""
    return sorted(name for name, result in _reds(jobs).items()
                  if result in FAILED and name not in GATES and caller_of(name) is not None)


def pending_tests(jobs: dict[str, str | None]) -> list[str]:
    """The unfinished jobs under a test caller in a listing still in progress, gates excluded.

    GitHub lists a reusable workflow's jobs once it starts, so a caller still waiting on its
    needs has none listed yet (by the time the publishable gate passes, every caller whose
    needs are builds and smokes has started)."""
    return sorted(name for name, result in jobs.items()
                  if result is None and name not in GATES and caller_of(name) is not None)


# The pending entry of a run that is not completed but lists no unfinished job yet.
RUN_FINISHING = "(the run itself has not concluded)"


def pending_in_run(jobs: dict[str, str | None]) -> list[str]:
    """What still runs in a listing of a run that has not completed: never empty.

    The unfinished test jobs; once none is left, the unfinished gates (acceptance, the final
    gate), which have not yet decided whether a red test job is a waivable leg or blocks; and
    ``RUN_FINISHING`` while GitHub has not concluded the run. So such a run only ships with
    ``--accept-pending``: ``--accept-waived`` needs a run whose gates concluded.
    """
    return (pending_tests(jobs)
            or sorted(name for name, result in jobs.items() if result is None)
            or [RUN_FINISHING])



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


def named(waivers: list[dict], run_id: int) -> dict[str, set[str]]:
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
    means nothing ran, and a red nobody read or nobody can see is never waived. A red caller
    no manual waiver clears is then auto-waived when ``auto_waive`` clears it.
    """
    excused, notes = _apply_manual(needs, waivers, run_id, jobs)
    automatic, blocking = auto_waive(jobs)
    for caller, row in needs.items():
        if caller not in WAIVABLE or excused[caller].get("result") not in FAILED:
            continue
        if caller not in automatic:
            notes.append(f"{caller}: NOT auto-waived, {blocking.get(caller, 'no failed job is listed under it')}")
            continue
        auto = automatic[caller]
        excused[caller] = {**row, "result": "success"}
        notes.append(f"{caller}: {row['result']} AUTO-WAIVED ({len(auto.legs)} failed test leg"
                     f"{'s' if len(auto.legs) != 1 else ''}: {'; '.join(auto.legs)})"
                     + (f"; COVERAGE LOST: no {', '.join(auto.lost)} leg passed" if auto.lost else ""))
    return excused, notes


def _apply_manual(needs: dict, waivers: list[dict], run_id: int,
                  jobs: dict[str, str | None]) -> tuple[dict, list[str]]:
    waived = named(waivers, run_id)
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


_ROW = ("{name, conclusion, id, html_url, "
        "steps: [(.steps // [])[] | {name, conclusion, started_at, completed_at}]} | @json")


def latest_rows(repository: str, run_id: int | str, run, *, attempts: int = 5,
                sleep=time.sleep) -> list[dict]:
    """Every job of the run's latest attempt: name, conclusion, id, html_url and step results.

    A release run lists ~700 jobs over several pages, and GitHub answers a page with a transient
    502 often enough that one failed listing used to crash every gate reading it.
    """
    argv = ["gh", "api", "--paginate", f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page={JOBS_PAGE_SIZE}",
            "--jq", f".jobs[] | {_ROW}"]
    for attempt in range(1, attempts + 1):
        try:
            rows = run(argv)
            break
        except subprocess.CalledProcessError:
            if attempt == attempts:
                raise
            sleep(5 * attempt)
    return [json.loads(line) for line in (rows or "").splitlines() if line.strip()]


def waived_green(jobs: dict[str, str | None], waivers: list[dict], run_id: int) -> bool:
    """A finished red run that is green but for waived or auto-waived tests.

    The final gate passed in the latest attempt, at least one of that attempt's jobs did not
    pass, and every one that did not belongs to a test caller a manual waiver of this run or
    ``auto_waive`` clears. The workflow run concludes ``failure`` whenever a test leg failed,
    so publication asks this instead. A red summary gate or a red outside the test callers
    keeps the run red, and so does a listing that shows no red at all: nothing explains it.
    """
    waived = named(waivers, run_id)
    red = {name for name, result in jobs.items() if result not in _PASSED}
    callers = {caller_of(name) for name in red}
    automatic, _blocking = auto_waive(jobs)
    return (bool(red) and jobs.get(COMPLETE) == "success" and None not in callers
            and all(caller in automatic or excuse(caller, jobs, waived.get(caller, set())) is None
                    for caller in callers))


def release_note(waivers: list[dict], auto: tuple[str, ...] | list[str] = (), run_url: str = "",
                 pending: tuple[str, ...] | list[str] = ()) -> str:
    """The block the published notes END with (owner rule: never at the top); empty when
    nothing was waived. ``auto`` are the auto-waived legs accepted at publish; ``pending``
    the test jobs still running when ``--accept-pending`` published."""
    where = f" in [the release run]({run_url})" if run_url else ""
    lines = [f"> Published with waived test: `{name}` ({waiver['reason']}, waived by @{waiver['waivedBy']})"
             for waiver in waivers for names in waiver["jobs"].values() for name in names]
    lines += [f"> Published with auto-waived test: `{name}` (failed{where}; accepted at publish)" for name in auto]
    if pending:
        lines.append(f"> Published before {len(pending)} test job{'s' if len(pending) != 1 else ''} finished"
                     f"{where}: " + ", ".join(f"`{name}`" for name in pending))
    return "\n".join(["> [!NOTE]", *lines]) if lines else ""
