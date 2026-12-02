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

Only the test callers in WAIVABLE can be waived. Builds, signing, candidate staging,
Docker build/tests/push and publication are not: their outputs are what ships, and the
Docker tests and the desktop smokes run inside build callers whose success the staging
and publish jobs require directly. A waiver names every failed job of each test caller it
covers, so the rerun of failed jobs cannot bring a red into that caller that nobody read.
"""
from __future__ import annotations

import json
import re

from scripts.releases.versioning import parse_attempt_ref, tag_record

# Each waivable gate job (a stable-release.yml job id) and the name GitHub prefixes its jobs
# with: the caller's ``name:``, or its id when it has none. tests/ci pins this to the workflow.
WAIVABLE = {
    "ci": "Full CI pipeline",
    "nix": "nix",
    "pm-bundle": "pm-bundle",
    "termux-checks": "termux-checks",
    "windows-live": "windows-live",
    "install-e2e": "Install and update E2E",
    "bootstrap-version": "Bootstrap installer release identity",
    "windows-packaged": "Windows signed-package acceptance",
    "macos-packaged-arm64": "macOS arm64 signed-package acceptance",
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
    return next((caller for caller, name in WAIVABLE.items()
                 if job == name or job.startswith((f"{name} / ", f"{name} ("))), None)


def plan(jobs: list[dict], names: list[str]) -> dict[str, list[str]]:
    """``{gate job: [waived job names]}`` for ``names``, checked against the latest attempt's jobs."""
    if not names:
        raise ValueError("name at least one failed test job to waive (--job)")
    conclusion = {str(job["name"]): job.get("conclusion") for job in jobs}
    covered: dict[str, list[str]] = {}
    for name in dict.fromkeys(names):
        if name not in conclusion:
            raise ValueError(f"no job named {name!r} in the run's latest attempt; give the exact job name")
        if conclusion[name] not in FAILED:
            raise ValueError(f"{name!r} is {conclusion[name] or 'not finished'}; only a failed job can be waived")
        caller = caller_of(name)
        if caller is None:
            raise ValueError(
                f"{name!r} is not a test job and cannot be waived. Only jobs of the test lanes "
                f"({', '.join(sorted(WAIVABLE.values()))}) can be; builds, signing, staging, Docker "
                "and publication never can. Fix it and rerun, or abandon the attempt.")
        covered.setdefault(caller, []).append(name)
    for caller, waived in covered.items():
        unnamed = sorted(name for name, result in conclusion.items()
                         if result in FAILED and caller_of(name) == caller and name not in waived)
        if unnamed:
            raise ValueError(f"{WAIVABLE[caller]} has other failed jobs; waive them too or fix them: "
                             + "; ".join(unnamed))
    return covered


def record(*, version: str, attempt: int, attempt_ref: str, run_id: int, run_attempt: int,
           jobs: dict[str, list[str]], reason: str, waived_by: str) -> dict:
    return validate({"schema": 1, "version": version, "attempt": attempt, "attemptRef": attempt_ref,
                     "runId": run_id, "runAttempt": run_attempt, "jobs": jobs,
                     "reason": reason, "waivedBy": waived_by}, attempt_ref=attempt_ref)


def _valid_jobs(jobs: object) -> bool:
    return (isinstance(jobs, dict) and bool(jobs)
            and all(caller in WAIVABLE and isinstance(names, list) and names
                    and all(isinstance(name, str) and caller_of(name) == caller for name in names)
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


def apply(needs: dict, waivers: list[dict], run_id: int,
          failed_jobs: frozenset[str] | set[str]) -> tuple[dict, list[str]]:
    """``needs`` with each waived red test caller of this run read as passed, and a line per waiver.

    ``failed_jobs`` are the run's failed job names now (latest attempt). A caller's red is
    excused only while every failed job under it is one a waiver names: the rerun of failed
    jobs can turn a sibling leg red, and a red nobody read is never waived.
    """
    waived: dict[str, set[str]] = {}
    lines: dict[str, list[str]] = {}
    for waiver in waivers:
        if waiver["runId"] != run_id:
            continue
        for caller, names in waiver["jobs"].items():
            waived.setdefault(caller, set()).update(names)
            lines.setdefault(caller, []).append(
                f"({'; '.join(names)}): {waiver['reason']}, waived by {waiver['waivedBy']}")
    excused, notes = dict(needs), []
    for caller, names in waived.items():
        row = needs.get(caller)
        if caller not in WAIVABLE or not isinstance(row, dict) or row.get("result") not in FAILED:
            continue
        unread = sorted(job for job in failed_jobs if caller_of(job) == caller and job not in names)
        if unread:
            notes.append(f"{caller}: NOT waived, a red no waiver names: {'; '.join(unread)}")
            continue
        excused[caller] = {**row, "result": "success"}
        notes.extend(f"{caller}: {row['result']} waived {line}" for line in lines[caller])
    return excused, notes


def latest_jobs(repository: str, run_id: int | str, run) -> dict[str, str | None]:
    """``{job name: conclusion}`` for every job of the run's latest attempt."""
    rows = run(["gh", "api", "--paginate", f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page=100",
                "--jq", ".jobs[] | [.name, .conclusion] | @json"])
    return {name: result for name, result in map(json.loads, (rows or "").splitlines())}


def waived_green(jobs: dict[str, str | None], waivers: list[dict], run_id: int) -> bool:
    """A finished red run that is green but for waived tests.

    The final gate passed in the latest attempt, and every job of that attempt that did not
    pass is one a waiver of this run names. The workflow run still concludes ``failure`` when
    a waived job fails its rerun, so publication asks this instead. A summary gate is never
    named by a waiver, so a red one keeps the run red.
    """
    named = {name for entry in waivers if entry["runId"] == run_id
             for names in entry["jobs"].values() for name in names}
    red = {name for name, result in jobs.items() if result not in _PASSED}
    return bool(named) and jobs.get(COMPLETE) == "success" and red <= named


def release_note(waivers: list[dict]) -> str:
    """The lines the published notes open with; empty when nothing was waived."""
    lines = [f"> Published with waived test: `{name}` ({waiver['reason']}, waived by @{waiver['waivedBy']})"
             for waiver in waivers for names in waiver["jobs"].values() for name in names]
    return "\n".join(["> [!NOTE]", *lines]) if lines else ""
