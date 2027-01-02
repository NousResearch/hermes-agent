"""Discover and reconcile stable releases in version order.

The planner is pure. Production discovery reads only remote annotated tags,
GitHub releases/runs, and the protected R2 head; execution flips exact release
IDs before advancing each eligible head oldest-first.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path

from scripts.releases import failure_report, lanes as lane_set, waiver, workflow_jobs
from scripts.releases.progress import error as log_error, group, log, logged_run, notice, warning
from scripts.releases.versioning import (
    marker_ref, outstanding_attempts, parse_attempt_ref, parse_marker_ref,
    tag_record, version_from_tag,
)

# One automatic rerun, and only for an infrastructure red (failure_report.infra): a red test
# leg is auto-waived in its own run, and a whole-job rerun of a real failure costs 15-100 min.
MAX_ATTEMPTS = 2
CLAIM_GRACE = timedelta(hours=1)


def _key(version: str) -> tuple[int, int, int]:
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def plan(claims: list[dict], *, head: str | None,
         requested_version: str | None = None, unfinished: dict | None = None,
         accept_waived: bool = False, accept_pending: bool = False) -> list[dict]:
    """Return each eligible draft flip immediately followed by its head advance.

    ``unfinished`` is the step that finishes the desktop head whose advance stopped after the head
    moved (_unfinished_desktop_head); it runs before anything newer. A green claim with
    auto-waived test legs publishes only when it is the requested version and the request
    accepted them (``release.py publish --accept-waived``): never by autopublish, never to
    flush a later green claim past it. A claim publishable while its tests still run
    (``pending``) needs ``accept_pending`` (``--accept-pending``) the same way.
    """
    ordered = sorted(claims, key=lambda claim: _key(claim["version"]))
    head_key = _key(head) if head is not None else None
    steps: list[dict] = []
    flush_green_chain = False

    for index, claim in enumerate(ordered):
        version = claim["version"]
        version_key = _key(version)
        state = claim["state"]

        if head_key is not None and version_key <= head_key:
            if state == "published" and unfinished is not None and version in unfinished.values():
                kind, = unfinished
                log(f"  plan {version}: its advance did not finish after the head moved — {kind} again")
                steps.append(unfinished)
                continue
            if state in {"published", "burned"}:
                log(f"  plan {version}: {state}, at or below head {head} — nothing to do")
                continue
            raise ValueError(f"refusing to move the head backwards from {head}")

        if state == "published":
            log(f"  plan {version}: published, above head {head} — advance")
            steps.append({"advance": version})
            continue
        if state == "burned":
            log(f"  plan {version}: burned — skipped")
            continue
        if state == "running":
            log(f"  plan {version}: still running — stop here; nothing newer can move past it")
            break
        if state != "green":
            raise ValueError(f"unknown claim state {state!r}")
        auto, pending = claim.get("auto_waived") or [], claim.get("pending") or []
        accepted = version == requested_version and (accept_pending or (accept_waived and not pending))
        if (auto or pending) and not accepted:
            flag = "--accept-pending" if pending else "--accept-waived"
            log(f"  plan {version}: green with {len(auto)} failed and {len(pending)} still-running test "
                f"job(s) — held until `release.py publish --version {version} {flag}`; stop")
            break

        has_later_green_claim = False
        for later in ordered[index + 1:]:
            if later["state"] == "running":
                break
            if later["state"] == "green":
                has_later_green_claim = True
                break
        eligible = (
            claim.get("autopublish", False)
            or version == requested_version
            or has_later_green_claim
            or flush_green_chain
        )
        if not eligible:
            log(f"  plan {version}: green but held — not autopublish, not requested "
                f"(requested={requested_version!r}), and no later green claim needs it; stop")
            break
        why = [name for name, hit in (
            ("autopublish", claim.get("autopublish", False)),
            ("requested", version == requested_version),
            ("a later green claim needs it", has_later_green_claim),
            ("flushing a green chain", flush_green_chain),
        ) if hit]
        log(f"  plan {version}: green — publish then advance ({', '.join(why)})")
        steps.extend(({"flip": version}, {"advance": version}))
        flush_green_chain = flush_green_chain or has_later_green_claim

    return steps


def output(argv: list[str]) -> str:
    return subprocess.check_output(argv, text=True, encoding="utf-8").strip()


def _pages(argv: list[str], run=output) -> list:
    pages = json.loads(run(["gh", "api", "--paginate", "--slurp", *argv]))
    if not isinstance(pages, list):
        raise ValueError("GitHub pagination returned an invalid response")
    return pages


def _release_rows(repository: str, run=output) -> list[dict]:
    rows = []
    for page in _pages([f"repos/{repository}/releases?per_page=100"], run):
        if not isinstance(page, list):
            raise ValueError("GitHub releases response is invalid")
        rows.extend(page)
    return rows


def _workflow_runs(repository: str, run=output) -> list[dict]:
    rows = []
    endpoint = f"repos/{repository}/actions/workflows/stable-release.yml/runs?event=workflow_dispatch&per_page=100"
    for page in _pages([endpoint], run):
        if not isinstance(page, dict) or not isinstance(page.get("workflow_runs"), list):
            raise ValueError("GitHub workflow runs response is invalid")
        rows.extend(page["workflow_runs"])
    return rows


def newest_run(runs: list[dict]) -> dict:
    """The run row that decides a claim: the newest attempt of its newest run.

    A claim may own several runs: ``release.py retry`` dispatches a NEW run of the same claim
    (scripts/releases/resume.py). The state, the infra rerun, the auto-waivers and the failure
    report are all read from this one row, so an older red run never outvotes its retry.
    """
    if any(not isinstance(row.get("id"), int) or isinstance(row.get("id"), bool) for row in runs):
        raise ValueError("Stable workflow run id is invalid")
    if not runs:
        raise ValueError("A claim with no workflow run has no newest run")
    return max(runs, key=lambda row: (row["id"], row.get("run_attempt") or 0))


def classify_runs(runs: list[dict], *, claimed_at: datetime | None = None,
                  now: datetime | None = None, has_draft: bool = False,
                  jobs: dict[str, str | None] | None = None, waivers: list[dict] = (),
                  infra: bool = False, publishable: bool = False) -> tuple[str, dict | None]:
    """Keep a failed claim live for one failed-job rerun, and only for an ``infra`` red.

    Success with a draft on the attempt ref is green: the final tag moves to
    publish. A missing draft after success is an error, because the tool is
    the only thing that deletes drafts; abandonment is the marker ref. A
    finished red run whose latest-attempt ``jobs`` are red only where this
    run's ``waivers`` name them, with the final gate green, is green too
    (waiver.waived_green): an auto-waived test leg leaves the run red. Any other red run
    is burned unless ``infra`` (every blocking red never reached its own work, or its log
    blames the network) and it has its one rerun left. A run still in progress is
    ``running``, unless ``publishable`` (its publishable gate passed): then it is green
    with pending tests.
    """
    if not runs:
        if claimed_at is None:
            raise ValueError("A claim without a workflow needs its immutable claim time")
        now = now or datetime.now(UTC)
        return ("running", None) if now < claimed_at + CLAIM_GRACE else ("burned", None)
    latest = newest_run(runs)
    attempt = latest.get("run_attempt")
    if not isinstance(attempt, int) or attempt < 1:
        raise ValueError("Stable workflow run attempt is invalid")
    if latest.get("status") != "completed":
        # Still testing, but every job whose output ships passed (_run_verdict lists what is pending).
        if publishable:
            if not has_draft:
                raise ValueError("Stable workflow is publishable without a draft release")
            return "green", None
        return "running", None
    if latest.get("conclusion") == "success" or (
            jobs is not None and waiver.waived_green(jobs, list(waivers), latest["id"])):
        if not has_draft:
            raise ValueError("Stable workflow succeeded without a draft release")
        return "green", None
    if attempt >= MAX_ATTEMPTS or not infra:
        return "burned", None
    return "running", {"run_id": latest["id"], "attempt": attempt}


def retry_due(records: list[dict]) -> list[dict]:
    """Return the oldest unresolved claim's retry, if it is waiting on one.

    No backoff: the failure event's own reconcile pass reruns the failed jobs,
    because nothing else wakes the reconciler to apply a delayed retry.
    """
    for record in records:
        if record.get("state") != "running":
            continue
        retry = record.get("retry")
        if retry is None:
            return []
        return [{
                "version": record["version"], "run_id": retry["run_id"],
                "attempt": retry["attempt"] + 1,
        }]
    return []


def classify_final_release(tag: str, claim_tag: str, release: dict | None) -> tuple[str, bool]:
    """Derive green/published/abandoned state from the exact GitHub release."""
    if release is None:
        return "burned", False
    if release.get("prerelease") is not False:
        raise ValueError(f"{tag} has no valid GitHub release")
    needs_retarget = release.get("tag_name") == claim_tag
    if release.get("tag_name") not in {claim_tag, tag}:
        raise ValueError(f"{tag} release identity changed")
    if release.get("draft") is True:
        return "green", needs_retarget
    if release.get("draft") is False and release.get("published_at"):
        if needs_retarget:
            raise ValueError(f"{claim_tag} was published before final retargeting")
        return "published", False
    raise ValueError(f"{tag} release state is invalid")


def _remote_tags(run=output) -> dict[str, dict[str, str]]:
    """Every remote receipt tag, attempt ref, abandon marker ref and waiver.

    Four listings, because a fetch or ls-remote glob is filtered here by the
    ref parsers, not widened.
    """
    refs: dict[str, dict[str, str]] = {}
    for line in run([
        "git", "ls-remote", "--tags", "origin",
        "refs/tags/v*", "refs/tags/rc.*", "refs/tags/abandoned-rc.*", "refs/tags/waived-rc.*",
    ]).splitlines():
        sha, ref = line.split()
        peeled = ref.endswith("^{}")
        tag = ref.removeprefix("refs/tags/").removesuffix("^{}")
        if (version_from_tag(tag) or parse_attempt_ref(tag)
                or parse_marker_ref(tag) or waiver.parse_waiver_ref(tag)):
            refs.setdefault(tag, {})["commit" if peeled else "object"] = sha
    return refs


def _tag_message(tag: str, expected_object: str, run=output) -> dict:
    local_object = run(["git", "rev-parse", f"refs/tags/{tag}"])
    if local_object != expected_object or run(["git", "cat-file", "-t", local_object]) != "tag":
        raise ValueError(f"{tag} differs from its remote annotated object")
    try:
        message = tag_record(run(["git", "tag", "-l", tag, "--format=%(contents)"]))
    except json.JSONDecodeError as error:
        raise ValueError(f"{tag} metadata is invalid") from error
    if not isinstance(message, dict):
        raise ValueError(f"{tag} metadata is invalid")
    return message


def _waivers(refs: dict[str, dict[str, str]], claim_tag: str, commit: str, run=output) -> list[dict]:
    """The waivers recorded on one attempt (scripts/releases/waiver.py), oldest first.

    Every reconcile reads every attempt's tags, so a malformed waiver tag is skipped with a
    warning, never raised: it cannot have turned a gate green (the gate refuses it), and
    raising here would fail every later publication pass.
    """
    found = sorted((parsed[1], tag) for tag in refs
                   if (parsed := waiver.parse_waiver_ref(tag)) and parsed[0] == claim_tag)
    records = []
    for _index, tag in found:
        try:
            if set(refs[tag]) != {"object", "commit"} or refs[tag]["commit"] != commit:
                raise ValueError(f"{tag} is not an annotated tag on {claim_tag}'s commit")
            records.append(waiver.validate(_tag_message(tag, refs[tag]["object"], run), attempt_ref=claim_tag))
        except ValueError as error:
            warning(f"ignoring waiver {tag}: {error}")
    return records


def _red_run_rows(repository: str, latest: dict | None, run=output) -> list[dict] | None:
    """The latest attempt's jobs of a finished red run, else None (nothing read)."""
    if latest is None or latest.get("status") != "completed" or latest.get("conclusion") == "success":
        return None
    return waiver.latest_rows(repository, latest["id"], run)


def infra_red(rows: list[dict], read_log) -> bool:
    """Whether every red that blocks the run is an infrastructure failure (failure_report.infra).

    The blocking reds are the red jobs that are not summary gates, auto-waived test legs or
    their aggregators; when only aggregators are red, they are their own cause. ``read_log``
    reads a job's log by id. No blocking red at all is never infra: nothing explains the red.
    """
    jobs = {row["name"]: row.get("conclusion") for row in rows}
    verdict = waiver.verdicts(jobs, [], 0)
    blocking = [row for row in rows if row["name"] in verdict
                and verdict[row["name"]].verdict is waiver.Verdict.BLOCKING]
    # A summary gate that died in its own setup (checkout, setup-pm) with nothing else red is
    # its own cause; one that failed its gate step only reports upstream reds.
    gates = [row for row in rows if row["name"] in waiver.GATES and row.get("conclusion") in failure_report.BAD]
    causes = ([row for row in blocking if not workflow_jobs.is_aggregator(row["name"])] or blocking
              or [row for row in gates if failure_report.INFRA_STEP.fullmatch(failure_report.failed_step(row))])
    return bool(causes) and all(failure_report.infra(row, read_log(row["id"]) if row.get("id") else "")
                                for row in causes)


def _run_verdict(repository: str, runs: list[dict], *, claimed_at: datetime, has_draft: bool,
                 waivers: list[dict], run, read_log) -> tuple[str, dict | None, list[str], list[str], str, str]:
    """``(state, retry, auto-waived or failed test jobs, pending test jobs, run URL, why)`` of a
    claim with no final tag, from the latest attempt of its newest run (``newest_run``).

    A run still in progress whose ``Stable release is publishable`` job passed is green with
    its unfinished test jobs ``pending`` (and any test job already red listed with the
    auto-waived ones): every job whose output ships has passed, and only
    ``release.py publish --accept-pending`` ships it before the tests end (``plan``).
    """
    latest = newest_run(runs) if runs else None
    rows = _red_run_rows(repository, latest, run)
    live = _publishable_rows(repository, latest, run)
    jobs = None if rows is None else {row["name"]: row.get("conclusion") for row in rows}
    state, retry = classify_runs(
        runs, claimed_at=claimed_at, has_draft=has_draft, jobs=jobs, waivers=waivers,
        infra=rows is not None and latest is not None and (latest.get("run_attempt") or 0) < MAX_ATTEMPTS
        and infra_red(rows, read_log),
        publishable=live is not None)
    auto: list[str] = []
    pending: list[str] = []
    if state == "green" and jobs is not None and latest is not None:
        auto = waiver.auto_waived(jobs, waivers, latest["id"])
    if state == "green" and live is not None:
        live_jobs = {row["name"]: row.get("conclusion") for row in live}
        auto, pending = waiver.failed_tests(live_jobs), waiver.pending_in_run(live_jobs)
    why = ("no Stable Release run yet" if latest is None else
           f"run {latest.get('id')} attempt {latest.get('run_attempt')} "
           f"{latest.get('status')}/{latest.get('conclusion') or '-'}")
    if pending:
        why += (f"; publishable with {len(pending)} test job(s) still running"
                + (f" and {len(auto)} failed" if auto else "") + ", needs --accept-pending")
    elif jobs is not None and state == "green":
        why += (f"; {len(auto)} auto-waived test leg(s) need --accept-waived" if auto
                else "; every red job is waived")
    if retry:
        why += f"; failed-job retry due (attempt {retry['attempt'] + 1} of {MAX_ATTEMPTS})"
    return state, retry, auto, pending, (latest or {}).get("html_url") or "", why


def _publishable_rows(repository: str, latest: dict | None, run=output) -> list[dict] | None:
    """The jobs of a run still in progress whose publishable gate passed, else None.

    Only a stable claim's run has that gate; a run still building lists it unfinished.
    """
    if latest is None or latest.get("status") == "completed":
        return None
    rows = waiver.latest_rows(repository, latest["id"], run)
    passed = any(row["name"] == waiver.PUBLISHABLE and row.get("conclusion") == "success" for row in rows)
    return rows if passed else None


def discover(repository: str, run=output, *, read_log=None) -> list[dict]:
    """Derive every stable claim state from remote refs and GitHub objects.

    ``read_log(job id)`` reads a failed job's log for the infra-rerun decision
    (failure_report.fetch_log by default: bounded retries, short per-try timeout).
    """
    read_log = read_log or (lambda job_id: failure_report.fetch_log(repository, job_id))
    from scripts.releases.stable import is_claim_run, tagger_epoch, validate_claim, validate_final

    log("Fetching stable receipt tags, attempt refs and abandon markers from origin")
    run([
        "git", "fetch", "origin", "+refs/tags/v*:refs/tags/v*",
        "+refs/tags/rc.*:refs/tags/rc.*",
        "+refs/tags/abandoned-rc.*:refs/tags/abandoned-rc.*",
        "+refs/tags/waived-rc.*:refs/tags/waived-rc.*",
    ])
    refs = _remote_tags(run)
    attempts = sorted(tag for tag in refs if parse_attempt_ref(tag))
    log(f"Found {len(refs)} remote stable refs: {len(attempts)} attempt refs, "
        f"{sum(1 for tag in refs if version_from_tag(tag))} receipt tags, "
        f"{sum(1 for tag in refs if parse_marker_ref(tag))} abandon markers")
    outstanding = outstanding_attempts(list(refs), lambda v: f"v{v}" in refs)
    if outstanding:
        log(f"Outstanding attempts (no receipt tag, not abandoned): "
            f"{', '.join(ref for *_rest, ref in outstanding)}")
    if len(outstanding) > 1:
        named = ", ".join(ref for *_rest, ref in outstanding)
        raise ValueError(f"more than one outstanding attempt ({named})")
    releases = _release_rows(repository, run)
    log(f"Read {len(releases)} GitHub releases")
    workflow_runs = _workflow_runs(repository, run)
    log(f"Read {len(workflow_runs)} dispatched Stable Release runs")
    records = []

    for claim_tag, claim_ref in refs.items():
        parsed = parse_attempt_ref(claim_tag)
        if parsed is None:
            continue
        version, attempt = parsed
        if set(claim_ref) != {"object", "commit"}:
            raise ValueError(f"{claim_tag} must be an annotated remote tag")
        tag = f"v{version}"
        commit = claim_ref["commit"]
        claim = _tag_message(claim_tag, claim_ref["object"], run)
        try:
            # Normalized: a claim cut before lanes existed reads as the lane set it gated.
            claim = validate_claim(claim, version=version, attempt=attempt, commit=commit)
        except ValueError as error:
            raise ValueError(f"{claim_tag} metadata is invalid") from error
        claim_epoch = claim["claimEpoch"]
        if tagger_epoch(claim_ref["object"], run) != claim_epoch:
            raise ValueError(f"{claim_tag} epoch differs from its annotated tagger timestamp")

        family_releases = [row for row in releases if row.get("tag_name") in {claim_tag, tag}]
        if len(family_releases) > 1:
            raise ValueError(f"{claim_tag} owns multiple GitHub releases")
        release = family_releases[0] if family_releases else None
        final_ref = refs.get(tag)
        waivers = _waivers(refs, claim_tag, commit, run)
        needs_retarget = False
        final = None
        retry = None
        auto_waived: list[str] = []
        pending: list[str] = []
        run_url = ""

        if marker_ref(version, attempt) in refs:
            # An abandoned attempt is spent whatever its version became: a later attempt
            # may have won and been tagged at another commit (v0.21.6: rc.4 after rc.1-3).
            state, retry = "burned", None
            why = f"abandon marker {marker_ref(version, attempt)} exists"
        elif final_ref is not None:
            if set(final_ref) != {"object", "commit"}:
                raise ValueError(f"{tag} must be an annotated remote tag")
            if final_ref["commit"] != commit:
                raise ValueError(f"{tag} points at a different commit than {claim_tag}")
            final = _tag_message(tag, final_ref["object"], run)
            try:
                validate_final(final, version=version, commit=commit, claim_tag=claim_tag,
                               claim_object=claim_ref["object"], claim=claim)
            except ValueError as error:
                raise ValueError(f"{tag} metadata differs from {claim_tag}") from error
            if release is None or release.get("id") != final["releaseId"]:
                state, needs_retarget = "burned", False
                why = (f"{tag} exists but its release {final['releaseId']} is "
                       + ("missing" if release is None else f"not the one found ({release.get('id')})"))
            else:
                state, needs_retarget = classify_final_release(tag, claim_tag, release)
                why = (f"{tag} receipt exists; release {release.get('id')} on "
                       f"{release.get('tag_name')}, draft={release.get('draft')}"
                       + ("; needs retarget onto the final tag" if needs_retarget else ""))
        else:
            if release is not None and (release.get("tag_name") != claim_tag
                                        or release.get("draft") is not True
                                        or release.get("prerelease") is not False):
                raise ValueError(f"{claim_tag} draft state is invalid")
            matching_runs = [row for row in workflow_runs if is_claim_run(
                title=row.get("display_title"), head_branch=row.get("head_branch"),
                head_sha=row.get("head_sha"), event=row.get("event"), path=row.get("path"),
                created_at=row.get("created_at"), claim_tag=claim_tag, commit=commit)]
            verdict = _run_verdict(repository, matching_runs, claimed_at=datetime.fromtimestamp(claim_epoch, tz=UTC),
                                   has_draft=release is not None, waivers=waivers, run=run, read_log=read_log)
            state, retry, auto_waived, pending, run_url, why = verdict
            why += f"; draft {'on ' + claim_tag if release is not None else 'missing'}"

        log(f"  {claim_tag} @ {commit[:10]}: {state.upper()} — {why}"
            + (" [autopublish]" if claim["autopublish"] else "")
            + f" [{lane_set.describe(claim['lanes'])}]")
        records.append({
            "version": version,
            "attempt": attempt,
            "state": state,
            "autopublish": claim["autopublish"],
            "lanes": claim["lanes"],
            "claim_tag": claim_tag,
            "claim_object": claim_ref["object"],
            "claim_epoch": claim_epoch,
            "tag": tag,
            "commit": commit,
            "release_id": release.get("id") if release else None,
            "needs_retarget": needs_retarget,
            "candidate_manifest_sha256": final["candidateManifestSha256"] if final else None,
            "docker_manifest_digest": final["dockerManifestDigest"] if final else None,
            "retry": retry if final_ref is None else None,
            "waivers": waivers,
            "auto_waived": auto_waived,
            "pending": pending,
            "run_url": run_url,
        })

    # Attempt order inside a version: git lists refs by name (rc.10 before rc.2), and
    # reconcile indexes by version with the last record winning, i.e. the newest attempt.
    return sorted(records, key=lambda record: (_key(record["version"]), record["attempt"]))


def channel_head(desktop_head: str | None, records: list[dict],
                 stable_alias_digest: str | None) -> str | None:
    """The newest version whose publication pass finished.

    A release that advances the desktop channel finishes when the protected R2
    head names it. One that does not finishes when the Docker ``stable`` alias
    carries the digest its final receipt binds, or, when it moves no channel at
    all, as soon as it is public.
    """
    versions = [desktop_head] if desktop_head is not None else []
    versions += [record["version"] for record in records
                 if record["state"] == "published"
                 and (not lane_set.moves_channels(record["lanes"])
                      or (stable_alias_digest is not None
                          and record["docker_manifest_digest"] == stable_alias_digest))]
    return max(versions, key=_key, default=None)


STABLE_POINTER = "releases/stable/release-candidates.json"


def _alias_state(record: dict, records: list[dict]) -> str:
    """Who holds the Docker aliases relative to ``record``: "newer", "unknown", "behind" or "current".

    A digest a newer published release carries means that release owns the aliases (the
    channel head read can have missed it on a registry error). An alias that cannot be read
    leaves the owner unknown. Recovery moves the aliases in neither case, so a registry error
    can never roll them back.
    """
    from scripts.releases import docker

    alias = docker.stable_alias_digest()
    if alias is None:
        return "unknown"
    if alias in {row["docker_manifest_digest"] for row in records if row["state"] == "published"
                 and _key(row["version"]) > _key(record["version"])}:
        return "newer"
    if alias != record["docker_manifest_digest"] or docker.stable_desktop_alias_behind(record["claim_tag"]):
        return "behind"
    return "current"


def _unfinished_desktop_head(env: dict, records: list[dict], read_archive, head: str | None) -> dict | None:
    """The step that finishes the protected desktop head's advance, or None when it finished.

    publish_release writes the candidate pointer last, after the head moves, and the Docker
    aliases move after that, slim before desktop, so a failure there leaves the head on a
    release that plan() would otherwise count as done. The pointer is the source channel's
    update target and the next release's upgrade baseline. A full ``advance`` repeats the
    Docker promotion too; while a newer release owns the aliases, or their owner cannot be
    read, only the desktop advance repeats (``finish``).
    """
    from hermes_cli.release_channels import ChannelError
    from scripts.releases import channel_releases

    desktop = channel_releases.stable_head_version(env)
    record = next((row for row in records if row["version"] == desktop and row["state"] == "published"
                   and lane_set.advances_desktop(row["lanes"])), None)
    if record is None:
        return None
    candidate = json.loads(read_archive(f"releases/tag/{record['claim_tag']}/release-candidates.json"))
    try:
        pointer = json.loads(read_archive(STABLE_POINTER))
    except ChannelError:
        pointer = None  # the head's own pointer write never landed
    if desktop != head:
        aliases = "newer"  # a newer release holds the channel head, and with it the aliases
    elif "docker" in record["lanes"]:
        aliases = _alias_state(record, records)
    else:
        aliases = "current"
    if aliases in {"newer", "unknown"}:
        return {"finish": desktop} if pointer != candidate else None
    return {"advance": desktop} if pointer != candidate or aliases == "behind" else None


RECONCILE_R2_BUDGET_SECONDS = 300.0
RECONCILE_R2_REQUEST_TIMEOUT = 60.0


def _reconcile_store(env: dict, records: list[dict], read_archive) -> None:
    import http.client
    from scripts.releases import r2, store

    # Channels are already durable; Store recovery must not depend on advancing them again.
    with (
        r2.time_budget(RECONCILE_R2_BUDGET_SECONDS, per_request_timeout=RECONCILE_R2_REQUEST_TIMEOUT),
        store.reconcile_session() as session,
    ):
        unpublished_claims = {
            row["claim_tag"] for row in records
            if row["state"] != "published" and row.get("claim_tag")
        }
        for record in sorted(records, key=lambda row: _key(row["version"]), reverse=True):
            if record["state"] != "published" or "windows-store" not in record["lanes"]:
                continue
            log(f"Reconciling the Microsoft Store submission for {record['tag']}")
            try:
                raw = read_archive(f"releases/tag/{record['claim_tag']}/release-candidates.json")
                if hashlib.sha256(raw).hexdigest() != record["candidate_manifest_sha256"]:
                    raise store.StoreError("the archived candidate manifest differs from the receipt")
                result = store.release_from_env(env, json.loads(raw))
            except (store.StoreError, ValueError, OSError, http.client.HTTPException, r2.R2RequestError) as error:
                warning(f"{error}. The release is published; check its Store submission in Partner Center.",
                        title="Microsoft Store")
                return
            # A newer public release may have failed its advisory upload, leaving an older one held.
            if result != "superseded":
                return
            owner_claim = session.pending_claim_tag()
            if owner_claim and owner_claim in unpublished_claims:
                return


def _reconcile_linux(records: list[dict]) -> None:
    """Promote diagnostic Linux AppImage stable feeds for the newest published opt-in release.

    Strictly non-blocking and one-way: channels are already durable when this runs,
    so a missing smoke receipt or any failure warns without failing or rolling back
    the release. Held rehearsals and abandoned claims are never ``published`` and
    produce zero R2 requests.
    """
    candidates = [
        record for record in sorted(records, key=lambda row: _key(row["version"]), reverse=True)
        if record["state"] == "published" and "linux" in record["lanes"]
    ]
    if not candidates:
        return
    from scripts.releases import linux, r2

    record = candidates[0]
    log(f"Reconciling the Linux AppImage updater feeds for {record['tag']}")
    try:
        with r2.time_budget(RECONCILE_R2_BUDGET_SECONDS, per_request_timeout=RECONCILE_R2_REQUEST_TIMEOUT):
            result = linux.publish_stable_record(record)
    except Exception as error:  # health: allow BLE001 -- the release is already durable, so nothing in this advisory lane may fail publication; the traceback is logged
        log(traceback.format_exc().rstrip())
        result = {"published": False, "reasons": [f"{type(error).__name__}: {error}"]}
    if result["published"]:
        log(f"Linux AppImage stable feeds reconciled for {record['tag']}: "
            f"written={result['written']} skipped={result['skipped']}")
        return
    # A refusal (no smoke receipt) leaves the feeds as stale as an R2 error does, so both warn.
    warning("; ".join(result["reasons"]) + ". The release is published; Linux AppImage feeds remain diagnostic.",
            title="Linux AppImage feeds")


# Light's own pass reads back its macOS packages and its Windows bundle, a few hundred MB.
LIGHT_R2_BUDGET_SECONDS = 900.0


def _reconcile_light(env: dict, records: list[dict]) -> str | None:
    """Publish the newest public release's Hermes Light; returns what must turn the pass red.

    Everything else is durable by now, so a failure here never undoes or blocks another channel. Light
    is the default download, so a macOS or Windows feed left behind still fails the pass, and the next
    pass repeats it. Linux is best effort and only warns (light.gates)."""
    record = next((row for row in sorted(records, key=lambda row: _key(row["version"]), reverse=True)
                   if row["state"] == "published" and "light" in row["lanes"]), None)
    if record is None:
        return None
    from scripts.releases import light, r2

    log(f"Reconciling the Hermes Light feeds for {record['tag']}")
    try:
        with r2.time_budget(LIGHT_R2_BUDGET_SECONDS, per_request_timeout=RECONCILE_R2_REQUEST_TIMEOUT):
            result = light.publish_stable(record, env["CLOUDFLARE_R2_PUBLIC_URL"])
    except Exception as error:  # health: allow BLE001 -- returned below and raised once every other channel finished; the traceback is logged
        log(traceback.format_exc().rstrip())
        return f"Hermes Light {record['tag']} was not published: {type(error).__name__}: {error}"
    log(f"Hermes Light {record['tag']}: {json.dumps(result, sort_keys=True)}")
    blocking = [platform for platform in result["failed"] if light.gates(platform, "stable")]
    return f"Hermes Light {record['tag']} was not published for {', '.join(blocking)}" if blocking else None


def _fail_for_light(error: str | None) -> None:
    """Turn the pass red for what ``_reconcile_light`` returned, now that nothing is left to do."""
    if error:
        raise ValueError(error)


def reconcile(env: dict, *, run=output, read_head=None, advance_head=None,
              read_archive=None, read_log=None) -> list[dict]:
    """Converge GitHub publication and protected heads oldest-first."""
    from scripts.releases import channel_releases, docker, stable

    repository = env["GITHUB_REPOSITORY"]
    run = logged_run(run)
    requested = env.get("REQUESTED_VERSION") or None
    log(f"Stable sequencer: repository={repository} requested={requested or '(none)'}")
    # The archive copy is the only authority for the candidate manifest digest;
    # nothing records it before the publication pass hashes it.
    read_archive = read_archive or channel_releases.read_archive_bytes
    with group("Discover stable claims"):
        records = discover(repository, run, read_log=read_log)
    retries = retry_due(records)
    if retries:
        for retry in retries:
            log(f"Rerunning failed jobs of {retry['version']}'s run {retry['run_id']} "
                f"(attempt {retry['attempt']} of {MAX_ATTEMPTS}); publication waits for it")
            endpoint = f"repos/{repository}/actions/runs/{retry['run_id']}"
            run([
                "gh", "api", "--method", "POST",
                f"{endpoint}/rerun-failed-jobs",
            ])
            for attempt in range(6):
                current = json.loads(run(["gh", "api", endpoint]))
                if (current.get("id") == retry["run_id"]
                        and current.get("run_attempt") == retry["attempt"]
                        and current.get("status") != "completed"):
                    break
                if attempt < 5:
                    log(f"  run {retry['run_id']} is at attempt {current.get('run_attempt')} "
                        f"({current.get('status')}); waiting 5s for attempt {retry['attempt']}")
                    time.sleep(5)
            else:
                raise ValueError(f"Stable retry {retry['run_id']} did not enter attempt {retry['attempt']}")
        notice(", ".join(f"{r['version']} retry attempt {r['attempt']} queued" for r in retries),
               title="Stable sequencer")
        return [{"retry": retry["version"], "attempt": retry["attempt"]} for retry in retries]
    for record in records:
        if record["needs_retarget"]:
            # Recovery for a publish that died after the receipt tag: the tag
            # exists and the release is still a draft, so the retarget and the
            # publication rerun. A public release can never be repaired.
            with group(f"Repair {record['version']}: retarget release {record['release_id']} "
                       f"onto {record['tag']} and publish it"):
                stable.edit_draft_release(repository, record["release_id"], record["tag"],
                                          record["commit"], waivers=record["waivers"],
                                          auto_waived=record["auto_waived"], pending=record["pending"],
                                          run_url=record["run_url"],
                                          run=run)
                stable.publish_release_draft(repository, record["release_id"], record["tag"],
                                             run=run)
    if any(record["needs_retarget"] for record in records):
        with group("Rediscover after repair"):
            records = discover(repository, run)

    read_head = read_head or (lambda: channel_head(
        channel_releases.stable_head_version(env), discover(repository, run),
        docker.stable_alias_digest()))
    with group("Read the stable channel head"):
        head = read_head()
        log(f"Channel head: {head or '(none)'}")
        unfinished = _unfinished_desktop_head(env, records, read_archive, head) if advance_head is None else None
    with group("Plan"):
        steps = plan(records, head=head, requested_version=requested, unfinished=unfinished,
                     accept_waived=env.get("ACCEPT_WAIVED") == "true",
                     accept_pending=env.get("ACCEPT_PENDING") == "true")
        log("Steps: " + (", ".join(f"{kind} {version}" for step in steps
                                   for kind, version in step.items()) or "(none)"))
    by_version = {record["version"]: record for record in records}

    production = advance_head is None
    if production:
        def production_advance(record: dict) -> None:
            if lane_set.advances_desktop(record["lanes"]):
                log(f"Advancing the protected desktop channel to {record['version']} from "
                    f"releases/tag/{record['claim_tag']}/ "
                    f"(receipt manifest {record['candidate_manifest_sha256']})")
                with tempfile.TemporaryDirectory() as directory:
                    channel_releases.advance_stable(env, record, Path(directory))
                log(f"Desktop channel head is now {record['version']}")
            else:
                log(f"{record['version']} did not build every desktop package the channel serves "
                    "(windows, macos-arm64): the desktop channel stays on the previous release")
            if "docker" in record["lanes"]:
                log(f"Tagging Docker {record['tag']}/stable/latest onto {record['claim_tag']} "
                    f"({record['docker_manifest_digest']})")
                # The final vX.Y.Z and the stable/latest aliases move onto the attempt's image here, in
                # the publication pass with the feed pointer, never in the green
                # build that pushed the image under the attempt ref.
                docker.promote_stable(record["claim_tag"], record["docker_manifest_digest"], record["tag"])
                log("Docker aliases moved")
        advance_head = production_advance

    for number, step in enumerate(steps, start=1):
        if "flip" in step:
            record = by_version[step["flip"]]
            with group(f"[{number}/{len(steps)}] Publish {record['version']}: write {record['tag']}, "
                       f"retarget release {record['release_id']} from {record['claim_tag']}, make it public"):
                # discover() ran before the receipt tag existed, so the record has no
                # receipt digests yet; the advance below must check the ones just written.
                record.update(stable.publish_attempt(
                    record, repository=repository, run=run, read_archive=read_archive))
                log(f"Receipt {record['tag']}: manifest {record['candidate_manifest_sha256']}, "
                    f"docker {record['docker_manifest_digest']}")
            notice(f"{record['tag']} is public", title="Stable sequencer")
        elif "finish" in step:
            record = by_version[step["finish"]]
            with group(f"[{number}/{len(steps)}] Finish {record['version']}'s desktop advance (a newer "
                       "release owns the Docker aliases)"), tempfile.TemporaryDirectory() as directory:
                channel_releases.advance_stable(env, record, Path(directory))
        else:
            record = by_version[step["advance"]]
            with group(f"[{number}/{len(steps)}] Advance channels to {record['version']}"):
                advance_head(record)
            notice(f"Stable channels advanced to {record['version']}", title="Stable sequencer")

    light_error = None
    with group("Verify"):
        attempts = discover(repository, run)
        final = {record["version"]: record for record in attempts}
    for step in steps:
        if "flip" in step and final[step["flip"]]["state"] != "published":
            raise ValueError(f"Stable release {step['flip']} did not publish")
    if requested and (requested not in final or final[requested]["state"] != "published"):
        raise ValueError(f"Requested stable release {requested} did not publish")
    if any("advance" in step for step in steps):
        expected = next(step["advance"] for step in reversed(steps) if "advance" in step)
        reached = read_head()
        log(f"Channel head after the pass: {reached} (planned {expected})")
        if reached != expected:
            raise ValueError("Stable protected head did not reach the planned version")
    if production:
        # Every attempt, not one per version: a draft an abandoned attempt uploaded still has an owner.
        _reconcile_store(env, attempts, read_archive)
        _reconcile_linux(list(final.values()))
        light_error = _reconcile_light(env, list(final.values()))
    # Verification can fail after the last channel write. On recovery the plan
    # is empty, but the published head still warrants an idempotent Canary check.
    if env.get("GITHUB_OUTPUT") and (steps or final.get(head, {}).get("state") == "published"):
        stable.emit({"check-canary": True}, env)
    log("Stable sequencer finished: " + (", ".join(
        f"{kind} {version}" for step in steps for kind, version in step.items()) or "nothing to do"))
    _fail_for_light(light_error)
    return steps


def main(argv: list[str] | None = None, env: dict | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if argv:
        raise ValueError("The stable sequencer takes no positional arguments")
    try:
        steps = reconcile(dict(os.environ if env is None else env))
    except Exception as exc:
        log_error(f"{type(exc).__name__}: {exc}", title="Stable sequencer failed")
        raise
    print(json.dumps(steps, sort_keys=True))


if __name__ == "__main__":
    main()
