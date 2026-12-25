"""Retry a Stable Release from any stage, reusing what an earlier run of the same claim built.

A GitHub run is pinned to the workflow code of the commit it was dispatched at, and a run
attempt reruns whole failed jobs at that old code. ``release.py retry`` instead dispatches a
NEW run of stable-release.yml on main (current CI code) for the SAME claim tag
(``rc.N-vX.Y.Z``). Admission resolves the claim to the same release commit exactly as the first
run did; this module then decides, per job, whether the new run executes it or takes the
earlier run's result:

- Stages before ``--from`` are reused and must have passed (or been reused) in an earlier run
  of the claim, except a diagnostic build, which runs again if it did not (nothing gates on
  it). ``--from failed`` reuses every job that passed and reruns only the rest.
  ``--rerun JOB`` forces a job to run even when it passed.
- A reused build is satisfied by its staged handoff receipts on R2
  (``releases/tag/<claim>/handoff-<name>.json`` and ``<group>-receipt.json``), each of which
  must name the claim and the admitted commit. A build whose handoff is already staged can't
  run again: staging is immutable (If-None-Match), so rebuilt bytes would be refused.
- A rerun job also reruns every job that consumes its artifact (DEPENDS), so a smoke never
  vouches for bytes it did not install.
- Planners and joins that stage nothing new (transitions, candidate-manifest, Docker, the
  gates and publication) always run: they are cheap and idempotent against the immutable
  archive.

The claim tag stays the release's only identity: the new run carries the same run-name
(``Stable release <claim>``), stages into the same ``releases/tag/<claim>/`` archive, and the
sequencer judges the claim by its newest run.

A test fix can also reach the same release: ``--test-ref REF`` makes an overlay commit, the
release commit with ``tests/`` (or ``--test-path`` files) taken from REF, pushed as
``retest-<claim>-<k>``. Admission accepts it only when its one parent is the release commit and
it changes nothing outside ``tests/``; the source test callers (OVERLAY_CALLERS) check it out
instead of the release commit, and install-e2e and the signed-package arms
(TESTED_COMMIT_CALLERS) check out its test code while their package identity stays the
release commit, so product code and every built artifact are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from scripts.releases import lanes as lane_set, waiver

STAGES = ("build", "bundle", "smoke", "acceptance", "gates")
FAILED = "failed"
# Every job a retry can take from an earlier run, and the stage it belongs to. Jobs not named
# here always run when their lanes are on.
JOB_STAGE: dict[str, str] = {
    "archive-inputs": "build",
    "candidates-darwin-arm64": "build",
    "candidates-win32-arm64": "build",
    "candidates-win32-x64": "build",
    "candidates-termux": "build",
    "candidates-linux-x64": "build",
    "candidates-linux-arm64": "build",
    "candidates-light": "build",
    "candidates-win32-bundle": "bundle",
    "smoke-darwin-arm64": "smoke",
    "smoke-win32-arm64": "smoke",
    "smoke-win32-x64": "smoke",
    "ci": "acceptance",
    "nix": "acceptance",
    "pm-bundle": "acceptance",
    "termux-checks": "acceptance",
    "windows-live": "acceptance",
    "install-e2e": "acceptance",
    "bootstrap-version": "acceptance",
    "windows-packaged": "acceptance",
    "macos-packaged-arm64": "acceptance",
}
ARCHIVE_INPUTS = "archive-inputs"
ARCHIVE_CONSUMERS = ("candidates-darwin-arm64", "candidates-win32-arm64", "candidates-win32-x64",
                     "candidates-termux", "candidates-linux-x64", "candidates-linux-arm64", "candidates-light")
# A job that tests or assembles another job's artifact reruns whenever that job reruns.
DEPENDS: dict[str, tuple[str, ...]] = {
    "candidates-win32-bundle": ("candidates-win32-arm64", "candidates-win32-x64"),
    "smoke-darwin-arm64": ("candidates-darwin-arm64",),
    "smoke-win32-arm64": ("candidates-win32-arm64",),
    "smoke-win32-x64": ("candidates-win32-x64",),
    "macos-packaged-arm64": ("candidates-darwin-arm64",),
    "windows-packaged": ("candidates-win32-bundle",),
}
# The staged handoffs each build call leaves on R2, and the signed group receipt its
# transitions job reads (stable.RECEIPT_TARGETS), with the job that reads it.
ARTIFACTS: dict[str, tuple[tuple[str, ...], str | None, str | None]] = {
    "candidates-darwin-arm64": (("darwin-arm64",), "darwin-arm64", "transitions-darwin-arm64"),
    "candidates-win32-arm64": (("win32-arm64",), None, None),
    "candidates-win32-x64": (("win32-x64",), None, None),
    "candidates-win32-bundle": (("windows-universal",), "win32-bundle", "transitions-win32"),
    "candidates-termux": (("termux",), None, None),
}
# The install smokes inside each diagnostic build call, by the name GitHub lists them under. Full
# Desktop's smokes are jobs of their own here; these only show as rows of their call.
DIAGNOSTIC_SMOKES: dict[str, tuple[str, ...]] = {
    "candidates-linux-x64": ("Smoke Linux x64 AppImage",),
    "candidates-linux-arm64": ("Smoke Linux arm64 AppImage",),
    "candidates-light": ("Linux x64 / Smoke Linux x64 AppImage", "Linux arm64 / Smoke Linux arm64 AppImage",
                         "Smoke Hermes Light on macOS arm64 (dmg)", "Smoke Hermes Light on macOS arm64 (zip)",
                         "Smoke Hermes Light on Windows x64", "Smoke Hermes Light on Windows arm64"),
}
# Source test callers that take the overlay commit: they check out `commit` for tests and
# product alike and bind no package identity to it.
OVERLAY_CALLERS = ("ci", "nix", "pm-bundle", "termux-checks", "windows-live")
# Callers that bind package identity to `commit` (HERMES_TESTED_COMMIT is compared with the
# packages' commit), so it stays the release commit; they check out the overlay's test code
# through their separate `tested-commit` input.
TESTED_COMMIT_CALLERS = ("install-e2e", "windows-packaged", "macos-packaged-arm64")
OVERLAY_ROOT = "tests/"
BAD_CONCLUSIONS = frozenset({"failure", "cancelled", "timed_out", "startup_failure",
                             "action_required", "stale", None})
RETEST_REF = re.compile(r"retest-(?P<claim>.+)-(?P<k>[1-9][0-9]*)")


@dataclass(frozen=True)
class Plan:
    """Which lane-enabled jobs the new run takes from earlier runs and which it runs."""

    reused: frozenset[str]
    fresh: frozenset[str]

    def jobs(self, runs: Mapping[str, bool]) -> dict[str, bool]:
        """The admitted ``jobs`` run flags with every reused job switched off."""
        return {job: bool(on) and job not in self.reused for job, on in runs.items()}


def parse_start(value: str) -> str:
    if value not in (*STAGES, FAILED):
        raise ValueError(f"unknown stage {value!r}; choose one of {', '.join((*STAGES, FAILED))}")
    return value


def parse_jobs(value: str | Iterable[str] | None) -> frozenset[str]:
    names = ([part.strip() for part in value.split(",")] if isinstance(value, str)
             else [str(part).strip() for part in value or ()])
    jobs = frozenset(name for name in names if name)
    unknown = sorted(jobs - set(JOB_STAGE))
    if unknown:
        raise ValueError(f"cannot rerun {', '.join(unknown)}: only {', '.join(JOB_STAGE)} are per-job")
    return jobs


def _wants_reuse(job: str, start: str, earlier: Mapping[str, str], rerun: frozenset[str]) -> bool:
    if job in rerun:
        return False
    if start == FAILED:
        return earlier.get(job) == "success"
    if STAGES.index(JOB_STAGE[job]) >= STAGES.index(start):
        return False
    if job not in earlier:
        # It never ran to a result (a packaged arm skipped for want of a published baseline): run
        # it again, so its own checks decide; nothing unproven is reused.
        return False
    if earlier.get(job) != "success":
        if job in lane_set.DIAGNOSTIC_CALLS:
            # Nothing gates on it, so a red one builds again beside the retry instead of refusing it.
            return False
        raise ValueError(f"{job} is {earlier.get(job, 'missing')} in the earlier run, so it cannot be "
                         f"reused; retry --from {JOB_STAGE[job]} or --from {FAILED}")
    return True


def plan(*, start: str, runs: Mapping[str, bool], earlier: Mapping[str, str],
         rerun: Iterable[str] = ()) -> Plan:
    """Split the claim's enabled jobs into reused and fresh.

    ``runs`` is the admitted lanes' run flag per job (lanes.jobs_to_run); ``earlier`` is each
    job's result across the claim's earlier runs (``claim_results``).
    """
    start = parse_start(start)
    forced = parse_jobs(rerun)
    enabled = [job for job in JOB_STAGE if runs.get(job)]
    reused = {job for job in enabled if job != ARCHIVE_INPUTS and _wants_reuse(job, start, earlier, forced)}
    changed = True
    while changed:
        changed = False
        for job in sorted(reused):
            if any(runs.get(dep) and dep not in reused for dep in DEPENDS.get(job, ())):
                reused.discard(job)
                changed = True
    # Pinned inputs feed only the builds: when none runs, nothing needs them archived again.
    if runs.get(ARCHIVE_INPUTS) and ARCHIVE_INPUTS not in forced and (
            earlier.get(ARCHIVE_INPUTS) == "success"
            or not any(runs.get(job) and job not in reused for job in ARCHIVE_CONSUMERS)):
        reused.add(ARCHIVE_INPUTS)
    return Plan(reused=frozenset(reused), fresh=frozenset(enabled) - reused)


_JOB_ID = re.compile(r"^  ([A-Za-z0-9_-]+):\s*$")
_JOB_NAME = re.compile(r"^    name:\s*(.+?)\s*$")


def job_names(text: str) -> dict[str, str]:
    """Each top-level job id of a workflow file and the name GitHub lists its jobs under.

    Read by line, not YAML: admission runs before any YAML package is installed, and a
    top-level job is a two-space key under ``jobs:`` whose own ``name:`` sits four spaces in.
    """
    names: dict[str, str] = {}
    current, in_jobs = None, False
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if not line.startswith(" "):
            in_jobs, current = line.rstrip() == "jobs:", None
            continue
        if not in_jobs:
            continue
        if match := _JOB_ID.match(line):
            current = match.group(1)
            names[current] = current
        elif current and (match := _JOB_NAME.match(line)):
            names[current] = match.group(1).strip("'\"")
    return names


def _belongs(row_name: str, shown: str) -> bool:
    return row_name == shown or row_name.startswith((f"{shown} / ", f"{shown} ("))


def call_result(rows: Iterable[Mapping], shown: str) -> str:
    """One top-level job's result from a run's latest-attempt job listing.

    A reusable call has no row of its own: it passed when every job under it finished green or
    skipped and at least one passed. All skipped means it never ran (lane off or reused).
    """
    conclusions = [row.get("conclusion") for row in rows if _belongs(str(row.get("name", "")), shown)]
    if not conclusions:
        return "missing"
    if any(conclusion in BAD_CONCLUSIONS for conclusion in conclusions):
        return "failure"
    if all(conclusion == "skipped" for conclusion in conclusions):
        return "skipped"
    if any(conclusion not in ("success", "skipped", "neutral") for conclusion in conclusions):
        return "failure"
    return "success"


def claim_results(runs: Iterable[Iterable[Mapping]], names: Mapping[str, str]) -> dict[str, str]:
    """Each reusable job's result, from the newest run of the claim in which it executed.

    ``runs`` is newest first. A job a retry reused shows only skipped rows in that run, so its
    verdict comes from the earlier run that really ran it; chained retries keep working.
    """
    results: dict[str, str] = {}
    for rows in runs:
        rows = list(rows)
        for job in JOB_STAGE:
            if job in results:
                continue
            shown = names.get(job, job)
            result = call_result(rows, shown)
            if result == "success" and any(call_result(rows, f"{shown} / {smoke}") != "success"
                                           for smoke in DIAGNOSTIC_SMOKES.get(job, ())):
                # Cancelled after its builds staged, or run without the smoke lane.
                result = "unsmoked"
            if result not in ("skipped", "missing"):
                results[job] = result
    return results


def _controller_run(row: Mapping, title: str) -> bool:
    """A run of the claim (by its run-name) the default-branch controller made: only reviewed
    code feeds a retry, so a lookalike dispatched from another branch is never reused."""
    from scripts.releases import stable

    return row.get("display_title") == title and stable.is_controller_dispatch(
        event=row.get("event"), path=row.get("path"), head_branch=row.get("head_branch"))


def claim_runs(rows: Iterable[Mapping], *, title: str, upto: int | None) -> list[dict]:
    """Completed controller runs of the claim, newest first, none newer than ``upto``."""
    found = [dict(row) for row in rows
             if _controller_run(row, title) and isinstance(row.get("id"), int)
             and row.get("status") == "completed"
             and (upto is None or row["id"] <= upto)]
    return sorted(found, key=lambda row: row["id"], reverse=True)


def reused_jobs(needs: Mapping) -> list[str]:
    """The jobs admission's ``reused`` output says this run takes from earlier runs ([] on a cut)."""
    raw = ((needs.get("admit") or {}).get("outputs") or {}).get("reused") or "[]"
    reused = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(reused, list) or any(name not in JOB_STAGE for name in reused):
        raise ValueError("Admitted reuse plan is invalid")
    return list(reused)


def apply_reuse(needs: Mapping) -> dict:
    """``needs`` with each job the admitted plan reused read as passed.

    Admission writes the plan into its own ``reused`` output after verifying every reused
    build's receipts, so a gate that lists ``admit`` among its needs reads it from there.
    Only a job that really skipped in this run is excused.
    """
    out = {name: dict(row) if isinstance(row, Mapping) else row for name, row in needs.items()}
    for name in reused_jobs(needs):
        row = out.get(name)
        if isinstance(row, dict) and row.get("result") == "skipped":
            out[name] = {**row, "result": "success"}
    return out


# --- receipt verification (admission) --------------------------------------------------------

def verify_artifacts(reused: Iterable[str], fresh: Iterable[str], *, runs: Mapping[str, bool],
                     lanes: Iterable[str], claim: Mapping, public_base: str,
                     read_handoff: Callable[[str], dict | None],
                     read_bytes: Callable[[str], bytes]) -> dict[str, str]:
    """Bind every reused build to its staged receipts and refuse to rebuild a staged one.

    ``read_handoff(name)`` returns the validated handoff receipt (identity and commit checked by
    handoff.read_receipt) or None when it is not staged. Returns the group receipt outputs the
    transitions jobs would otherwise get from the skipped build call.
    """
    from scripts.releases import stable

    base = public_base.rstrip("/")
    archive = claim["claim_tag"]
    outputs: dict[str, str] = {}
    for job in sorted(set(reused) & set(ARTIFACTS)):
        names, receipt, reader = ARTIFACTS[job]
        for name in lane_set.handoffs(lanes, names):
            staged = read_handoff(name)
            if staged is None:
                raise ValueError(f"{job} passed earlier but handoff-{name}.json is not staged under {archive}")
            if staged.get("commit") != claim["commit"] or staged.get("tag") != archive:
                raise ValueError(f"handoff-{name}.json names another release")
        if receipt is None or not runs.get(reader or ""):
            continue
        url = f"{base}/releases/tag/{archive}/{receipt}-receipt.json"
        data = read_bytes(url)
        stable.validate_receipt(json.loads(data), receipt, claim["tag"], claim["commit"], base,
                                claim["claim_epoch"], archive=archive)
        outputs[f"{receipt}-receipt-url"] = url
        outputs[f"{receipt}-receipt-sha256"] = hashlib.sha256(data).hexdigest()
    for job in sorted(set(fresh) & set(ARTIFACTS)):
        names, _receipt, _reader = ARTIFACTS[job]
        staged = [name for name in lane_set.handoffs(lanes, names) if read_handoff(name) is not None]
        if staged:
            raise ValueError(f"{job} cannot rebuild: {', '.join(staged)} already staged under {archive} "
                             "(immutable); reuse it or cut a new attempt")
    return outputs


def validate_overlay(commit: str, overlay: str, run) -> str:
    """Admit an overlay test commit: one parent, the release commit, and only tests/ changed."""
    if not re.fullmatch(r"[a-f0-9]{40}", overlay or ""):
        raise ValueError("Test overlay must be an exact commit")
    run(["git", "fetch", "origin", overlay])
    parents = run(["git", "rev-list", "--parents", "-n", "1", overlay]).split()[1:]
    if parents != [commit]:
        raise ValueError("Test overlay must have the release commit as its only parent")
    changed = [path for path in run(["git", "diff", "--name-only", "--no-renames", commit, overlay]).splitlines()
               if path]
    if not changed:
        raise ValueError("Test overlay changes nothing")
    outside = [path for path in changed if not path.startswith(OVERLAY_ROOT)]
    if outside:
        raise ValueError(f"Test overlay changes product code: {', '.join(outside[:5])}")
    return overlay


# --- admission entry -------------------------------------------------------------------------

def _gh_pages(run, endpoint: str) -> list:
    return json.loads(run(["gh", "api", "--paginate", "--slurp", endpoint]) or "[]")


def earlier_results(env: Mapping, claim_tag: str, run) -> tuple[dict[str, str], int]:
    """The claim's per-job results across its completed earlier runs, and the newest run read."""
    from scripts.releases import stable

    repository = env["GITHUB_REPOSITORY"]
    upto = int(env["RESUME_RUN"]) if env.get("RESUME_RUN") else None
    pages = _gh_pages(run, f"repos/{repository}/actions/workflows/stable-release.yml/runs"
                           "?event=workflow_dispatch&per_page=100")
    rows = [row for page in pages for row in page.get("workflow_runs", [])]
    current = int(env["GITHUB_RUN_ID"]) if env.get("GITHUB_RUN_ID") else None
    found = [row for row in claim_runs(rows, title=stable.claim_run_title(claim_tag), upto=upto)
             if row["id"] != current]
    if not found:
        raise ValueError(f"no completed Stable Release run of {claim_tag} to reuse"
                         + (f" at or before run {upto}" if upto else ""))
    if upto is not None and found[0]["id"] != upto:
        raise ValueError(f"run {upto} is not a completed Stable Release run of {claim_tag}")
    listings = []
    for row in found:
        jobs = _gh_pages(run, f"repos/{repository}/actions/runs/{row['id']}/jobs?filter=latest"
                              f"&per_page={waiver.JOBS_PAGE_SIZE}")
        listings.append([job for page in jobs for job in page.get("jobs", [])])
    from scripts.releases.workflow_jobs import ROOT, WORKFLOWS

    names = job_names((WORKFLOWS / ROOT).read_text(encoding="utf-8-sig"))
    return claim_results(listings, names), found[0]["id"]


RECEIPT_LIMIT = 1024 * 1024
FETCH_TRIES = 4


def read_public_bytes(url: str, base: str, *, opener=None, sleep=None) -> bytes:
    """A staged receipt's exact bytes (its digest is what the transitions job pins).

    Short per-try timeout and bounded retries with backoff: a blip must not fail admission.
    """
    import urllib.error
    import urllib.request
    from urllib.parse import urlsplit

    target, origin = urlsplit(url), urlsplit(base)
    if target.scheme != "https" or (target.scheme, target.netloc) != (origin.scheme, origin.netloc):
        raise ValueError("Receipt is outside the release origin")
    opener = opener or urllib.request.urlopen
    sleep = sleep or time.sleep
    for attempt in range(FETCH_TRIES):
        try:
            with opener(url, timeout=20) as response:
                data = response.read(RECEIPT_LIMIT + 1)
            if len(data) > RECEIPT_LIMIT:
                raise ValueError("Receipt exceeds the metadata limit")
            return data
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429:
                raise
            if attempt == FETCH_TRIES - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == FETCH_TRIES - 1:
                raise
        sleep(2 ** attempt)
    raise AssertionError("unreachable")


def admit_resume(env: Mapping, admitted: Mapping, runs: dict[str, bool], run) -> dict:
    """The admit outputs a retry adds: run flags with reuse applied, the plan and receipts."""
    from scripts.releases.handoff import read_receipt
    from scripts.releases.r2 import R2RequestError

    start = env.get("RESUME_FROM") or ""
    overlay = env.get("TEST_COMMIT") or ""
    base = (env.get("CLOUDFLARE_R2_PUBLIC_URL") or "").rstrip("/")
    outputs = {"reused": "[]", "public-base": base, "test-commit": "", "reused-from-run": ""}
    if overlay:
        outputs["test-commit"] = validate_overlay(admitted["commit"], overlay, run)
    if not start:
        if env.get("RESUME_RERUN"):
            raise ValueError("rerun needs a resume-from stage")
        return {**outputs, "jobs": runs}
    if admitted["policy"] == "commit":
        raise ValueError("A commit build is cheap to cut again; retry takes stable and canary claims")
    earlier, newest = earlier_results(env, admitted["claim_tag"], run)
    chosen = plan(start=start, runs=runs, earlier=earlier, rerun=parse_jobs(env.get("RESUME_RERUN")))

    def read_handoff(name: str) -> dict | None:
        for attempt in range(FETCH_TRIES):
            try:
                return read_receipt(admitted["claim_tag"], admitted["commit"], name, public_base=base)
            except R2RequestError as error:
                if error.status in (403, 404):
                    return None
                if error.status < 500 or attempt == FETCH_TRIES - 1:
                    raise
            except OSError:
                if attempt == FETCH_TRIES - 1:
                    raise
            time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    receipts = verify_artifacts(chosen.reused, chosen.fresh, runs=runs, lanes=admitted["lanes"],
                                claim=admitted, public_base=base, read_handoff=read_handoff,
                                read_bytes=lambda url: read_public_bytes(url, base))
    return {**outputs, **receipts, "jobs": chosen.jobs(runs),
            "reused": json.dumps(sorted(chosen.reused), separators=(",", ":")),
            "reused-from-run": str(newest)}


def describe(chosen: Plan) -> str:
    lines = ["Reused from the earlier run:", *(f"  - {job}" for job in sorted(chosen.reused))]
    lines += ["Runs fresh:", *(f"  - {job}" for job in sorted(chosen.fresh))]
    return "\n".join(lines)


# --- release.py retry ------------------------------------------------------------------------

def overlay_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """The test paths an overlay replaces: tests/ by default, each one inside it."""
    chosen = tuple(path.strip().strip("/") for path in paths if path.strip()) or (OVERLAY_ROOT.rstrip("/"),)
    for path in chosen:
        inside = path == OVERLAY_ROOT.rstrip("/") or path.startswith(OVERLAY_ROOT)
        if not inside or ".." in path.split("/"):
            raise ValueError(f"--test-path {path!r} is outside {OVERLAY_ROOT}")
    return chosen


def make_overlay(repo, commit: str, test_ref: str, paths: Iterable[str], *, index_file: str) -> str:
    """Commit the release tree with ``paths`` taken from ``test_ref``; return the new commit.

    Built in a private index (the user's index and work tree are never touched); its one
    parent is the release commit, so admission can prove nothing else changed.
    """
    import os
    import subprocess

    env = {**os.environ, "GIT_INDEX_FILE": index_file}

    def git(*args: str, stdin: str | None = None) -> str:
        return subprocess.run(["git", *args], cwd=repo, env=env, input=stdin, capture_output=True,
                              text=True, encoding="utf-8", check=True, timeout=120).stdout.strip()

    source = git("rev-parse", "--verify", f"{test_ref}^{{commit}}")
    git("read-tree", commit)
    for path in overlay_paths(paths):
        # Mode 0 removes an index entry, so files the fix deleted leave the overlay too.
        removed = [f"0 {'0' * 40}\t{line.split(chr(9), 1)[1]}"
                   for line in git("ls-tree", "-r", "--full-tree", commit, "--", path).splitlines()]
        entries = git("ls-tree", "-r", "--full-tree", source, "--", path).splitlines()
        if removed or entries:
            git("update-index", "--index-info", stdin="\n".join([*removed, *entries]) + "\n")
    tree = git("write-tree")
    if tree == git("rev-parse", f"{commit}^{{tree}}"):
        raise ValueError(f"{test_ref} has the same {', '.join(overlay_paths(paths))} as the release commit")
    return git("commit-tree", tree, "-p", commit,
               "-m", f"Test overlay: {', '.join(overlay_paths(paths))} from {test_ref} ({source[:12]}) on {commit[:12]}")


def retest_ref(claim_tag: str, existing: Iterable[str]) -> str:
    taken = [int(match["k"]) for name in existing
             if (match := RETEST_REF.fullmatch(name)) and match["claim"] == claim_tag]
    return f"retest-{claim_tag}-{max(taken, default=0) + 1}"


def require_overlay_consumer(chosen: Plan, test_ref: str) -> None:
    """Refuse a --test-ref no fresh job would check out: the retry would pass untested."""
    consumers = (*OVERLAY_CALLERS, *TESTED_COMMIT_CALLERS)
    if test_ref and not chosen.fresh & set(consumers):
        raise ValueError(f"--test-ref {test_ref}: every test caller is reused, so no job would run the fixed "
                         f"tests; add --rerun for the caller(s) to test ({', '.join(consumers)})")


def dispatch_command(repository: str, claim_tag: str, *, start: str, reuse_run: int | None,
                     rerun: Iterable[str], test_commit: str) -> list[str]:
    command = ["gh", "workflow", "run", "stable-release.yml", "--ref", "main", "--repo", repository,
               "--raw-field", f"tag={claim_tag}", "--raw-field", f"resume-from={parse_start(start)}"]
    if reuse_run is not None:
        command += ["--raw-field", f"reuse-run={reuse_run}"]
    if rerun:
        command += ["--raw-field", f"rerun={','.join(sorted(parse_jobs(rerun)))}"]
    if test_commit:
        command += ["--raw-field", f"test-commit={test_commit}"]
    return command


def preview(inspect, repository: str, claim_tag: str, lanes, policy: str, *, start: str,
            reuse_run: int | None, rerun: Iterable[str]) -> tuple[Plan, int]:
    """The plan admission will compute, read the same way, so a bad --from fails before dispatch."""
    def run(argv: list[str]) -> str:
        return inspect(argv)

    from scripts.releases import stable

    env = {"GITHUB_REPOSITORY": repository, "RESUME_RUN": str(reuse_run) if reuse_run else ""}
    listed = json.loads(inspect(["gh", "api", f"repos/{repository}/actions/workflows/stable-release.yml/runs"
                                              "?event=workflow_dispatch&per_page=100"]) or "{}")
    if any(_controller_run(row, stable.claim_run_title(claim_tag)) and row.get("status") != "completed"
           for row in listed.get("workflow_runs", [])):
        raise ValueError(f"a {claim_tag} run is still in progress; wait for it or cancel it first")
    earlier, newest = earlier_results(env, claim_tag, run)
    runs = lane_set.jobs_to_run(lanes, policy)
    return plan(start=start, runs=runs, earlier=earlier, rerun=rerun), newest
