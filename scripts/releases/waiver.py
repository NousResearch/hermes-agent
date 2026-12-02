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
staging and publish jobs require directly. Inside a test caller, its planners (tag pickers,
matrix expansion, area detection) and reporting jobs are never waivable either, and a red one
keeps the caller blocking: a skipped or never-expanded matrix tested nothing. A caller's
aggregate gate (``Source matrix gate``, ``All required checks pass``) is never named; its red
is excused only while every other red under the caller is a waived leg, at least one waived
leg is red, and each coverage group the caller declares (install-e2e: each OS's source legs)
still has a leg that passed. A waiver names every failed leg of each caller it covers, so the
rerun of failed jobs cannot bring a red into that caller that nobody read. Excusing a red
caller needs positive evidence: a red caller with no failed job listed under it, or a job
with a conclusion this module does not know, is never excused.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from scripts.releases.versioning import parse_attempt_ref, tag_record


@dataclass(frozen=True)
class Caller:
    """A waivable gate job (a stable-release.yml reusable-workflow caller) and its jobs' shapes.

    ``name`` is the prefix GitHub gives its jobs (the caller's ``name:``, or its id). ``legs``
    fullmatches the part after ``"<name> / "`` of an executed test leg; ``None`` means the
    caller is one job, named ``name``, that is itself the test. ``gates`` are its aggregate
    gates (that same part). ``coverage`` fullmatches a source leg with a ``group`` that must
    keep one passed leg, for each of ``groups``, whenever a gate's red is excused.
    """

    name: str
    legs: re.Pattern | None = None
    gates: frozenset[str] = frozenset()
    coverage: re.Pattern | None = None
    groups: frozenset[str] = frozenset()

    def local(self, job: str) -> str | None:
        """``job`` without this caller's prefix, ``""`` for the caller's only job, else None."""
        if job == self.name:
            return ""
        prefix = f"{self.name} / "
        return job[len(prefix):] if job.startswith(prefix) else None

    def is_leg(self, job: str) -> bool:
        local = self.local(job)
        if local is None:
            return False
        return local == "" if self.legs is None else bool(local and self.legs.fullmatch(local))

    def is_gate(self, job: str) -> bool:
        return self.local(job) in self.gates


# Anything under a caller that is neither a leg nor a gate (planners, setup, lints, reporting)
# is never waivable and a red one blocks. Legs are an allowlist, so a job added later is
# blocking until it is named here. tests/ci pins the names to the workflows.
CI_SUITES = ("Python tests", "OS-specific tests", "Desktop core E2E", "Desktop E2E",
             "Desktop update E2E", "Catalog tests", "Rust tests", "Remote terminal backends",
             "Bootstrap installer")
NIX_SUITES = ("nix flake check",)


def _suites(names: tuple[str, ...]) -> re.Pattern:
    return re.compile(r"(?:" + "|".join(map(re.escape, names)) + r")(?: / .+)?")


WAIVABLE = {
    "ci": Caller("Full CI pipeline", _suites(CI_SUITES), gates=frozenset({"All required checks pass (v2)"})),
    "nix": Caller("nix", _suites(NIX_SUITES)),
    "pm-bundle": Caller("pm-bundle", re.compile(r"bundle .+")),
    "termux-checks": Caller("termux-checks"),
    "windows-live": Caller("windows-live", re.compile(r".+ live E2E .+")),
    "install-e2e": Caller(
        "Install and update E2E", re.compile(r"(?:linux|macos|windows): .+ / .+"),
        gates=frozenset({"Source matrix gate"}),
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
    return next((caller for caller, shape in WAIVABLE.items() if shape.local(job) is not None), None)


def leg_of(job: str) -> str | None:
    """The waivable gate job whose executed test leg ``job`` is, or None (not waivable)."""
    caller = caller_of(job)
    return caller if caller is not None and WAIVABLE[caller].is_leg(job) else None


def excuse(caller: str, jobs: dict[str, str | None], waived: set[str]) -> str | None:
    """Why the red ``caller`` stays blocking with ``waived`` legs read as passed, or None.

    ``jobs`` is the run's latest attempt, ``{name: conclusion}``. The red is excused only on
    positive evidence: a failed job is listed under the caller, every one is a waived leg or
    the caller's gate, a waived leg is among them, every job under it has a known conclusion,
    and when a gate is red, each coverage group still has a leg that passed.
    """
    shape = WAIVABLE[caller]
    mine = {name: result for name, result in jobs.items() if shape.local(name) is not None}
    unknown = sorted(name for name, result in mine.items() if result not in FAILED | _PASSED)
    if unknown:
        return f"jobs with no known conclusion: {'; '.join(unknown)}"
    failed = {name for name, result in mine.items() if result in FAILED}
    if not failed:
        return "no failed job is listed under it, so nothing shows what its red is"
    unread = sorted(name for name in failed
                    if not ((shape.is_leg(name) and name in waived) or shape.is_gate(name)))
    if unread:
        return f"a red no waiver names: {'; '.join(unread)}"
    if not failed & waived:
        return f"only its gate is red ({'; '.join(sorted(failed))}); no waived leg explains it"
    if shape.coverage is not None and any(shape.is_gate(name) for name in failed):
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
    covered: dict[str, list[str]] = {}
    for name in dict.fromkeys(names):
        if name not in conclusion:
            raise ValueError(f"no job named {name!r} in the run's latest attempt; give the exact job name")
        if conclusion[name] not in FAILED:
            raise ValueError(f"{name!r} is {conclusion[name] or 'not finished'}; only a failed job can be waived")
        caller = leg_of(name)
        if caller is None:
            raise ValueError(
                f"{name!r} is not a test leg and cannot be waived. Only executed test legs of the test "
                f"lanes ({', '.join(sorted(shape.name for shape in WAIVABLE.values()))}) can be; their "
                "planners and aggregate gates, builds, signing, staging, Docker and publication never "
                "can (a lane's aggregate gate is excused with its legs). Fix it and rerun, or abandon "
                "the attempt.")
        covered.setdefault(caller, []).append(name)
    for caller, waived in covered.items():
        unnamed = sorted(name for name, result in conclusion.items()
                         if result in FAILED and leg_of(name) == caller and name not in waived)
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


def _valid_jobs(jobs: object) -> bool:
    return (isinstance(jobs, dict) and bool(jobs)
            and all(caller in WAIVABLE and isinstance(names, list) and names
                    and all(isinstance(name, str) and leg_of(name) == caller for name in names)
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


def latest_jobs(repository: str, run_id: int | str, run) -> dict[str, str | None]:
    """``{job name: conclusion}`` for every job of the run's latest attempt."""
    rows = run(["gh", "api", "--paginate", f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page=100",
                "--jq", ".jobs[] | [.name, .conclusion] | @json"])
    return {name: result for name, result in map(json.loads, (rows or "").splitlines())}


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
