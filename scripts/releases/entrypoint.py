"""The thin release entrypoint: claim an attempt, cut the draft, dispatch the gate.

Nothing here builds. The claim is an annotated attempt ref ``rc.<N>-vX.Y.Z``
pushed as exactly that ref. A version is spent only by publication: an attempt
that fails is abandoned with a marker ref, and the next cut is attempt N+1 of
the same version. At most one attempt, of any version, is outstanding.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from scripts.releases import failure_report, lanes as lane_set, stable, waiver
from scripts.releases.draft_warning import draft_body
from scripts.releases.versioning import (
    SEED, attempt_ref, derive_next_version, marker_ref, next_attempt,
    outstanding_attempts, parse_attempt_ref, parse_marker_ref,
)

WORKFLOW = "stable-release.yml"
# A fetch refspec may hold one ``*``; the parsers filter what the globs over-match.
_ATTEMPT_GLOBS = ("rc.*", "abandoned-rc.*")
# Local namespace for the remote's release-line branches, kept apart from the user's own remotes.
_RELEASE_LINE_PREFIX = "hermes-release"


class ReleaseRefused(RuntimeError):
    """The release cannot proceed, and nothing was silently skipped."""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8").strip()


def _claims(repo: Path, remote: str) -> list[str]:
    """Every attempt ref and abandon marker ref on ``remote``, fetched.

    The remote is the only authority. A local tag that was never pushed (a
    failed claim, a hand-made ref) is not a claim and must not count. The
    listed refs are fetched by exact name before this returns, so the list and
    its objects are one snapshot: a claim pushed after an earlier fetch is
    local here, and a stray local tag of a listed name is replaced by the
    remote's.
    """
    listed = _git(repo, "ls-remote", "--tags", remote, *(f"refs/tags/{glob}" for glob in _ATTEMPT_GLOBS))
    refs = (line.split("\t", 1)[1].removeprefix("refs/tags/")
            for line in listed.splitlines() if "\t" in line)
    claims = sorted({ref for ref in refs if parse_attempt_ref(ref) or parse_marker_ref(ref)})
    if claims:
        _git(repo, "fetch", remote, *(f"+refs/tags/{ref}:refs/tags/{ref}" for ref in claims))
    return claims


def _claim_commit(repo: Path, tag: str) -> str:
    return _git(repo, "rev-parse", f"{tag}^{{commit}}")


def _refresh_claims(repo: Path, remote: str) -> None:
    # Pruned, so a deleted release/* branch stops admitting commits. Tags are
    # fetched separately: pruning there would delete local-only claim tags.
    _git(repo, "fetch", "--prune", remote, *stable.release_line_refspecs(_RELEASE_LINE_PREFIX))
    _git(repo, "fetch", remote, *(f"+refs/tags/{glob}:refs/tags/{glob}" for glob in _ATTEMPT_GLOBS))


def _require_release_line(repo: Path, commit: str) -> None:
    """The commit must be on the remote's ``main`` or a ``release/*`` branch."""
    if not _git(repo, *stable.release_line_contains(commit, _RELEASE_LINE_PREFIX)[1:]):
        raise ReleaseRefused(f"{commit} is not on the remote's main or a release/* branch")


def _claim_collision(repo: Path, remote: str, tag: str, error: Exception) -> ReleaseRefused:
    subprocess.run(["git", "tag", "--delete", tag], cwd=repo, capture_output=True, check=False)
    try:
        _git(repo, "fetch", remote, f"+refs/tags/{tag}:refs/tags/{tag}")
        details = _git(
            repo, "for-each-ref", f"refs/tags/{tag}",
            "--format=%(taggername)|%(taggerdate:iso-strict)|%(*objectname)",
        )
    except subprocess.CalledProcessError:
        return ReleaseRefused(f"claim {tag} could not be pushed: {error}")
    actor, when, commit = details.split("|", 2)
    return ReleaseRefused(f"{tag} was claimed by {actor} at {when} for {commit}")


def _outstanding_attempts(repo: Path, remote: str) -> list[tuple[str, int, str]]:
    """Attempts with no abandon marker whose version has no final tag on ``remote``.

    The predicate is the shared one in ``versioning``; this wrapper only owns
    the remote lookup of the final tags.
    """
    published: dict[str, bool] = {}

    def is_published(version: str) -> bool:
        if version not in published:
            published[version] = bool(_git(repo, "ls-remote", remote, f"refs/tags/v{version}"))
        return published[version]

    return outstanding_attempts(_claims(repo, remote), is_published)


def _outstanding_attempt(repo: Path, remote: str) -> tuple[str, int, str] | None:
    """The one outstanding attempt as ``(version, attempt, ref)``, or None."""
    outstanding = _outstanding_attempts(repo, remote)
    if len(outstanding) > 1:
        refs = ", ".join(ref for *_rest, ref in outstanding)
        raise ReleaseRefused(
            f"more than one outstanding attempt ({refs}) — abandon all but one before releasing")
    return outstanding[0] if outstanding else None


RUN_FIELDS = "databaseId,url,headBranch,headSha,displayTitle,status,event,createdAt"


def _is_claim_run(row: dict, claim_tag: str, commit: str) -> bool:
    # `gh run list --workflow` lists only the controller workflow's runs and has no path field.
    return stable.is_claim_run(
        title=row.get("displayTitle"), head_branch=row.get("headBranch"),
        head_sha=row.get("headSha"), event=row.get("event"), path=stable.CONTROLLER_PATH,
        created_at=row.get("createdAt"), claim_tag=claim_tag, commit=commit)


def _list_workflow_runs(run_gh, repository: str) -> list[dict]:
    """Recent runs of ``WORKFLOW`` from ``gh run list``, refusing unparseable JSON."""
    raw = run_gh([
        "gh", "run", "list", "--repo", repository, "--workflow", WORKFLOW, "--limit", "100",
        "--json", RUN_FIELDS,
    ])
    try:
        rows = json.loads(raw or "[]")
    except json.JSONDecodeError as error:
        raise ReleaseRefused(f"gh run list returned invalid JSON: {error}") from error
    if not isinstance(rows, list):
        raise ReleaseRefused("gh run list returned non-list JSON")
    return [row for row in rows if isinstance(row, dict)]


def _attempt_run(execute, repository: str, ref: str, commit: str) -> dict | None:
    """The newest workflow run for ``ref`` at ``commit`` (a retry is a newer run of the same
    claim, and the sequencer judges by it too: sequencer.newest_run), or None when none is listed."""
    rows = _list_workflow_runs(execute, repository)
    return max((row for row in rows if _is_claim_run(row, ref, commit)
                and row.get("url") and isinstance(row.get("databaseId"), int)),
               key=lambda row: row["databaseId"], default=None)


def _refuse_outstanding(outstanding: tuple[str, int, str], *, repo: Path, remote: str,
                        repository: str, execute) -> ReleaseRefused:
    """Print the blocking run and both ways out, then return the refusal to raise."""
    version, _attempt, ref = outstanding
    run = _attempt_run(execute, repository, ref, _claim_commit(repo, ref))
    lines = [f"{ref} is outstanding: it has no abandon marker and v{version} is not published."]
    lines.append(f"Workflow: {run['url']}" if run else f"No workflow run is listed for {ref}.")
    lines += ["If the attempt is unfixable, abandon it:",
              f"    python scripts/release.py abandon --version {version} --remote {remote}"]
    if run:
        lines += ["If the attempt is fixable, rerun its failed jobs:",
                  f"    gh run rerun {run['databaseId']} --failed --repo {repository}"]
    print("\n".join(lines), file=sys.stderr)
    return ReleaseRefused(f"{ref} is outstanding — publish or abandon it first")


def _require_ancestry(repo: Path, commit: str, published_commit: str | None) -> None:
    """A new attempt descends from the published stable head; abandoned attempts do not bind it."""
    if published_commit is None:
        return
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", published_commit, commit], cwd=repo, capture_output=True, check=False)
    if ancestor.returncode != 0:
        raise ReleaseRefused(
            f"{commit} does not descend from the published stable head {published_commit}")


def _next_claim_epoch(repo: Path, claims: list[str]) -> int:
    """One past the newest claim epoch; ``claims`` are fetched, so their objects are local."""
    epochs = _git(repo, "for-each-ref", "refs/tags/rc.*", "--format=%(refname:strip=2) %(taggerdate:unix)")
    previous = [int(stamp) for ref, _, stamp in (line.partition(" ") for line in epochs.splitlines())
                if ref in claims and parse_attempt_ref(ref) and stamp.isdigit()]
    return max(int(time.time()), max(previous, default=0) + 1)


# GitHub refuses a release body longer than this with HTTP 422.
GITHUB_BODY_LIMIT = 125_000


def _changelog(repo: Path, repository: str, *, commit: str, tag: str, version: str,
               published: tuple[str, str | None], no_changelog: bool) -> str:
    """The commit changelog from the stable base to the cut commit.

    GitHub's generate-notes lists merged pull requests since the last published
    release, so it is empty on a repository that merges none (a fork).
    """
    from scripts import release as release_script

    published_version, base = published
    receipt = f"v{published_version}"
    if base is None and subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{receipt}^{{commit}}"],
            cwd=repo, capture_output=True, check=False).returncode == 0:
        # Before the first publication the seed version's tag is the base.
        base = receipt
    commits = release_script.get_commits(since_tag=base, until=commit, cwd=repo)
    return release_script.generate_changelog(
        commits, tag, version, repo_url=f"https://github.com/{repository}",
        prev_tag=receipt if base else None, no_changelog=no_changelog,
    )


def _abandon_confirmed(outstanding: tuple[str, int, str], confirm_abandon: Callable[[str], bool],
                       refusal: ReleaseRefused, *, repo: Path, remote: str, repository: str,
                       execute, inspect) -> None:
    """Abandon exactly the attempt the person approved, or raise ``refusal``.

    The prompt can sit open while another operator abandons it and cuts the
    next one; ``abandon`` would then clear that new attempt too. So the remote
    is read again after the answer and anything but the same single attempt
    is refused.
    """
    version, attempt, ref = outstanding
    if not confirm_abandon(ref):
        raise refusal
    if _outstanding_attempt(repo, remote) != outstanding:
        raise ReleaseRefused(f"{ref} changed while waiting for an answer — nothing was abandoned")
    print(abandon_steps([_abandon_attempt(version, attempt, ref, repo=repo, remote=remote,
                                          repository=repository, execute=execute, inspect=inspect)]),
          file=sys.stderr)


def release(commit: str, *, bump: str, repo: Path, remote: str, repository: str,
            execute, autopublish: bool = False, no_changelog: bool = False,
            lanes: frozenset[str] = lane_set.DEFAULT,
            published: tuple[str, str | None] = (SEED, None),
            run_wait: float = 0, sleep=time.sleep,
            confirm_abandon: Callable[[str], bool] | None = None, inspect=None) -> dict:
    """Claim the next attempt of the derived version, cut its draft, and start the gate.

    ``published`` is the stable channel's ``(version, commit)``; the commit is
    None before the first publication. ``lanes`` (what to build and test, see
    scripts/releases/lanes.py) is written into the claim, which is the one
    record every later job reads.
    ``run_wait`` is how many seconds to keep looking for the dispatched run;
    GitHub lists it a moment after the dispatch returns.
    ``confirm_abandon`` is asked about an outstanding attempt's ref; only a
    caller with a person at the terminal passes one. It is asked only after the
    new cut has passed every check that can refuse it. A yes abandons that one
    attempt (so it needs ``inspect``, which cancels runs and deletes the draft)
    and the cut goes on; no confirmer, or a no, is the refusal.
    """
    _refresh_claims(repo, remote)
    _require_release_line(repo, commit)
    outstanding = _outstanding_attempt(repo, remote)
    refusal = None
    if outstanding is not None:
        refusal = _refuse_outstanding(outstanding, repo=repo, remote=remote,
                                      repository=repository, execute=execute)
        if confirm_abandon is None:
            raise refusal
    published_version, published_commit = published
    _require_ancestry(repo, commit, published_commit)
    version = derive_next_version(published=published_version, bump=bump)
    if _git(repo, "ls-remote", remote, f"refs/tags/v{version}"):
        # A final tag records a started publication. Until its GitHub release is
        # public the published identity still names the previous version.
        raise ReleaseRefused(
            f"v{version} already has a final tag. Its publication is still finishing. "
            "Wait for Stable Release Publication, then cut again.")
    claims = _claims(repo, remote)
    attempt = next_attempt(version, claims)
    tag = attempt_ref(version, attempt)
    # Built before the claim: a body GitHub refuses would otherwise burn the attempt.
    body = draft_body(version=version, attempt_ref=tag, notes=_changelog(
        repo, repository, commit=commit, tag=tag, version=version, published=published,
        no_changelog=no_changelog,
    ))
    if len(body) > GITHUB_BODY_LIMIT:
        raise ReleaseRefused(
            f"the {tag} draft body is {len(body)} characters; GitHub accepts at most "
            f"{GITHUB_BODY_LIMIT}. Nothing was claimed.\n"
            "Write the changelog by hand, in this order:\n"
            f"  1. python scripts/release.py changelog --commit {commit} --bump {bump} "
            f"--remote {remote} > changelog.md\n"
            "     Do this before step 2: once the retry claims this attempt, changelog numbers the next one.\n"
            "  2. Re-run the same release command with --no-changelog.\n"
            "  3. Edit changelog.md down in your editor and paste it into the draft release body.")
    if refusal is not None:
        # Everything that can refuse the new cut has run, so a yes cannot
        # destroy the old attempt and then fail to replace it. The attempt
        # number ignores markers, so abandoning does not change ``tag``.
        _abandon_confirmed(outstanding, confirm_abandon, refusal, repo=repo, remote=remote,
                           repository=repository, execute=execute, inspect=inspect)
    claim_epoch = _next_claim_epoch(repo, claims)
    claim = json.dumps({
        "schema": 1,
        "version": version,
        "attempt": attempt,
        "commit": commit,
        "autopublish": autopublish,
        "lanes": sorted(lanes),
        "lanesRevision": lane_set.LANES_REVISION,
        "claimEpoch": claim_epoch,
    }, sort_keys=True, separators=(",", ":"))
    subprocess.check_output(
        # -f replaces a local-only tag of this name (not a claim, so never on
        # the remote); the push below stays non-forcing.
        ["git", "tag", "-f", "-a", tag, commit, "-m", claim], cwd=repo,
        text=True, encoding="utf-8",
        env={**os.environ, "GIT_COMMITTER_DATE": f"@{claim_epoch} +0000"},
    )
    try:
        _git(repo, "push", remote, f"refs/tags/{tag}")
    except subprocess.CalledProcessError as error:
        raise _claim_collision(repo, remote, tag, error) from error
    ref = f"refs/tags/{tag}"
    remote_ref = dict(line.split()[::-1] for line in _git(
        repo, "ls-remote", remote, ref, f"{ref}^{{}}",
    ).splitlines())
    if (remote_ref.get(ref) != _git(repo, "rev-parse", ref)
            or remote_ref.get(f"{ref}^{{}}") != commit):
        raise ReleaseRefused(f"claim {tag} did not persist with exact remote custody")
    # The pre-check and the push are not one atomic step: a concurrent cut of a
    # different version passes the same check. Re-read before anything starts.
    _refresh_claims(repo, remote)
    _outstanding_attempt(repo, remote)
    try:
        # The body carries a warning at both ends, so it is handed over as a file.
        file = tempfile.NamedTemporaryFile(
            "w", suffix=".md", delete=False, encoding="utf-8", newline="\n")
        try:
            file.write(body)
        finally:
            file.close()
        try:
            # gh prints the new release's page. A draft is not reachable
            # through releases/tag/<tag> (GitHub serves it at an untagged-*
            # URL), so this printed page is the only link to it.
            url = (execute([
                "gh", "release", "create", tag, "--repo", repository,
                "--verify-tag", "--draft", "--notes-file", file.name,
                "--title", f"Hermes Agent v{version}",
            ]) or "").strip()
        finally:
            os.unlink(file.name)
        execute([
            "gh", "workflow", "run", WORKFLOW, "--ref", stable.CONTROLLER_BRANCH, "--repo", repository,
            "--raw-field", f"tag={tag}",
        ])
        run_url = _await_run(execute, repository, tag, wait=run_wait, sleep=sleep)
    except Exception as exc:
        raise ReleaseRefused(f"release {tag} never started: {exc}") from exc
    return {"version": version, "tag": tag, "commit": commit, "url": url, "repository": repository,
            "final_url": f"https://github.com/{repository}/releases/tag/v{version}",
            "run_url": run_url, "autopublish": autopublish,
            "lanes": lanes}


RUN_POLL_SECONDS = 2
RUN_WAIT_SECONDS = 30


def _await_run(execute, repository: str, tag: str, *, wait: float, sleep) -> str:
    """The dispatched run's URL, polling up to ``wait`` seconds. Empty if it never lists."""
    polls = int(wait // RUN_POLL_SECONDS)
    for poll in range(polls + 1):
        run_url = _dispatched_run(execute([
            "gh", "run", "list", "--repo", repository, "--workflow", WORKFLOW, "--limit", "100",
            "--json", RUN_FIELDS,
        ]), tag)
        if run_url or poll == polls:
            return run_url
        sleep(RUN_POLL_SECONDS)
    return ""


def _dispatched_run(raw: str, tag: str) -> str:
    """The run URL for the claim ref. Empty when the list has no such run yet."""
    try:
        rows = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return ""
    matched = [row for row in rows if isinstance(row, dict) and row.get("url")
               and row.get("displayTitle") == stable.claim_run_title(tag)
               and stable.is_controller_dispatch(event=row.get("event"), path=stable.CONTROLLER_PATH,
                                                 head_branch=row.get("headBranch"))]
    if len(matched) != 1:
        return ""
    return str(matched[0]["url"])


def _latest_run(raw: str) -> str:
    """The URL of the newest listed run. Empty when the list names none."""
    try:
        rows = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return ""
    for row in rows:
        if isinstance(row, dict) and row.get("url"):
            return str(row["url"])
    return ""


def _release_view(tag: str, repository: str, inspect) -> dict | None:
    try:
        return json.loads(inspect([
            "gh", "release", "view", tag, "--repo", repository,
            "--json", "tagName,isDraft,isPrerelease",
        ]))
    except ReleaseRefused as exc:
        if "not found" in str(exc).lower():
            return None
        raise


def _outstanding_ref(repo: Path, remote: str, version: str) -> str:
    """The attempt ref whose draft the publication pass must find."""
    attempt = next_attempt(version, _claims(repo, remote)) - 1
    if attempt < 1:
        raise ReleaseRefused(f"stable {version} has no claimed attempt to publish")
    return attempt_ref(version, attempt)


def _preflight_publish(version: str, repository: str, inspect, head_version,
                       repo: Path | None, remote: str | None) -> None:
    requested = tuple(map(int, version.split(".")))
    head = head_version()
    if head and tuple(map(int, head.split("."))) >= requested:
        raise ReleaseRefused(f"stable {version} is burned or superseded by {head}")
    if repo is None or remote is None:
        raise ValueError("preflight needs the release repository to find the attempt ref")
    # The draft lives on the attempt ref, never on the final tag and never on
    # the old v{version}-rc shape.
    _refresh_claims(repo, remote)
    attempt_ref = _outstanding_ref(repo, remote, version)
    rows = [(tag, row) for tag in (f"v{version}", attempt_ref)
            if (row := _release_view(tag, repository, inspect)) is not None]
    if len(rows) != 1 or rows[0][0] != attempt_ref or rows[0][1].get("isDraft") is not True:
        raise ReleaseRefused(f"stable {version} is burned or has no release draft")


def failure_state(version: str, *, repository: str, inspect, repo: Path, remote: str,
                  read_log=None) -> dict:
    """The outstanding attempt's auto-waived (or, mid-run, failed) test jobs, its still-running
    test jobs and its failure report, read live from the run's latest attempt (so a rerun of
    a fixed test updates them).

    ``{"auto": [job names], "pending": [job names], "report": markdown, "run_url": str}``.
    A finished run reports its reds; a run still in progress reports only once its
    ``Stable release is publishable`` gate passed (every job whose output ships is green),
    and then lists every unfinished and every failed test job. Otherwise all are empty.
    """
    ref = _outstanding_ref(repo, remote, version)
    commit = _claim_commit(repo, ref)
    listed = _attempt_run(inspect, repository, ref, commit)
    empty = {"auto": [], "pending": [], "report": "", "run_url": (listed or {}).get("url", "")}
    if listed is None:
        return empty
    run_id = int(listed["databaseId"])
    rows = waiver.latest_rows(repository, run_id, inspect)
    jobs = {row["name"]: row.get("conclusion") for row in rows}
    read_log = read_log or (lambda job_id: failure_report.fetch_log(repository, job_id))
    title = f"Failure report: {ref} ({listed.get('url', '')})"
    if listed["status"] != "completed":
        if jobs.get(waiver.PUBLISHABLE) != "success":
            return empty
        auto, pending = waiver.failed_tests(jobs), waiver.pending_in_run(jobs)
        failures = failure_report.collect(rows, waiver.pending_verdicts(jobs), read_log=read_log)
        report = failure_report.markdown(failures, title=title, auto=auto, pending=pending,
                                         publish_hint="Publishing ships before they finish.")
        return {**empty, "auto": auto, "pending": pending, "report": report}
    recorded = waiver.read(repository, ref, commit, inspect)
    auto = waiver.auto_waived(jobs, recorded, run_id)
    verdict = waiver.verdicts(jobs, recorded, run_id)
    if not verdict:
        return {**empty, "auto": auto}
    failures = failure_report.collect(rows, verdict, read_log=read_log)
    report = failure_report.markdown(failures, title=title, auto=auto, publish_hint="Publishing ships past them.",
                                     lost=failure_report.lost_coverage(jobs))
    return {**empty, "auto": auto, "report": report}


def _refuse_unaccepted(version: str, found: dict, *, accept_waived: bool, accept_pending: bool) -> None:
    if found["pending"] and not accept_pending:
        raise ReleaseRefused(
            f"{found['report']}\n\nv{version} is publishable: every build, signature, staged artifact, "
            f"smoke and Docker image passed, but {len(found['pending'])} test job(s) above are still running"
            + (f" and {len(found['auto'])} failed" if found["auto"] else "") + ". "
            "Wait for them, or ship now with --accept-pending (the release notes end with the list).")
    if found["auto"] and not (accept_waived or accept_pending):
        raise ReleaseRefused(
            f"{found['report']}\n\nv{version} is green with {len(found['auto'])} auto-waived test failure(s) above. "
            f"Read the report; to publish past them, run again with --accept-waived "
            f"(the release notes end with one line per waived test).")


_UNFINISHED_RUN = frozenset({"queued", "in_progress", "waiting", "pending", "requested"})


def _refuse_running_publication(inspect, repository: str) -> None:
    """An --accept-pending pass while another publication pass is queued or running would
    stack a second pass behind it; refuse until that one finished."""
    listed = json.loads(inspect([
        "gh", "run", "list", "--repo", repository, "--workflow", "stable-release-publication.yml",
        "--json", "databaseId,url,status", "--limit", "20"]) or "[]")
    busy = [row for row in listed if row.get("status") in _UNFINISHED_RUN]
    if busy:
        raise ReleaseRefused(f"a Stable Release Publication pass is {busy[0]['status']} ({busy[0].get('url', '')}); "
                             "wait for it to finish, then publish again")


def publish(version: str, *, repository: str, dispatch, inspect=None, head_version=None,
            repo: Path | None = None, remote: str | None = None, accept_waived: bool = False,
            accept_pending: bool = False, state=None) -> dict:
    """Request ordered publication through the one production sequencer.

    ``state()`` is the attempt's ``failure_state``. An attempt with auto-waived test legs is
    refused, with its report, unless ``accept_waived``; one whose tests still run is refused
    unless ``accept_pending`` (which also accepts any test already red). The dispatch then
    carries the acceptance, because the sequencer holds such an attempt otherwise.
    """
    tag = f"v{version}"
    from hermes_cli.update_channel import STABLE_TAG_RE

    if not STABLE_TAG_RE.fullmatch(tag):
        raise ReleaseRefused(f"{version} is not a stable version")
    if inspect is not None and head_version is not None:
        _preflight_publish(version, repository, inspect, head_version, repo, remote)
    found = {"auto": [], "pending": [], "report": "", **(state() if state is not None else {})}
    _refuse_unaccepted(version, found, accept_waived=accept_waived, accept_pending=accept_pending)
    if found["pending"] and inspect is not None:
        _refuse_running_publication(inspect, repository)
    dispatch([
        "gh", "workflow", "run", "stable-release-publication.yml",
        "--repo", repository, "--raw-field", f"version={version}",
        *(["--raw-field", "accept-waived=true"] if found["auto"] and not found["pending"] else []),
        *(["--raw-field", "accept-pending=true"] if found["pending"] else []),
    ])
    return {"requested": tag, "version": version, "repository": repository,
            "auto_waived": list(found["auto"]), "pending": list(found["pending"]), "report": found["report"]}


def _in_progress_runs(inspect, repository: str, tag: str, commit: str) -> list[dict]:
    """Release runs of ``tag`` that have not completed, as ``gh run list`` rows."""
    rows = _list_workflow_runs(inspect, repository)
    return [row for row in rows if row.get("status") != "completed" and _is_claim_run(row, tag, commit)]


def _abandon_attempt(version: str, attempt: int, tag: str, *, repo: Path, remote: str,
                     repository: str, execute, inspect=None) -> dict:
    cancelled: list[str] = []
    if inspect is not None:
        draft = _release_view(tag, repository, inspect)
        if draft is not None and draft.get("isDraft") is not True:
            raise ReleaseRefused(f"{tag} is published and cannot be abandoned")
        for run in _in_progress_runs(inspect, repository, tag, _claim_commit(repo, tag)):
            execute(["gh", "run", "cancel", str(run["databaseId"]), "--repo", repository, "--force"])
            cancelled.append(run["url"])
        if draft is not None:
            execute(["gh", "release", "delete", tag, "--repo", repository, "--yes"])
    marker = marker_ref(version, attempt)
    message = json.dumps({"schema": 1, "version": version, "attempt": attempt, "attemptRef": tag},
                         sort_keys=True, separators=(",", ":"))
    # -f replaces a local-only marker of this name; the push stays non-forcing.
    _git(repo, "tag", "-f", "-a", marker, f"{tag}^{{commit}}", "-m", message)
    try:
        _git(repo, "push", remote, f"refs/tags/{marker}")
    except subprocess.CalledProcessError as error:
        raise _claim_collision(repo, remote, marker, error) from error
    return {"version": version, "tag": tag, "marker": marker, "repository": repository,
            "cancelled": cancelled}


def abandon(version: str, *, repo: Path, remote: str, repository: str, execute, inspect=None) -> list[dict]:
    """Clear every outstanding attempt of ``version``, oldest first. Attempt refs stay; markers are the record.

    Each attempt's in-progress runs are cancelled and its draft deleted before
    its marker exists: a live run can autopublish the draft, a cleared attempt
    with a live draft could still be published by hand, and once the marker is
    written there is no outstanding attempt left to retry the cleanup against.
    This reads every outstanding attempt, not the one-attempt view, so it
    clears all of them when a concurrent cut left more than one. An attempt
    that fails stops the loop; the ones already cleared stay cleared and a
    rerun picks up the rest.
    """
    _refresh_claims(repo, remote)
    matching = sorted(found for found in _outstanding_attempts(repo, remote) if found[0] == version)
    if not matching:
        raise ReleaseRefused(f"stable {version} has no outstanding attempt to abandon")
    return [_abandon_attempt(version, attempt, tag, repo=repo, remote=remote,
                             repository=repository, execute=execute, inspect=inspect)
            for _version, attempt, tag in matching]


def _run_jobs(inspect, repository: str, run_id: int) -> list[dict]:
    """Every job of the run's latest attempt, as ``{"name", "conclusion"}`` rows."""
    pages = json.loads(inspect([
        "gh", "api", "--paginate", "--slurp",
        f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page={waiver.JOBS_PAGE_SIZE}",
    ]) or "[]")
    return [{"name": job["name"], "conclusion": job.get("conclusion")}
            for page in pages for job in page.get("jobs", [])]


def waive(version: str, jobs: list[str], reason: str, *, repo: Path, remote: str, repository: str,
          execute, inspect) -> dict:
    """Record a waiver for failed test jobs of the outstanding attempt, then rerun its failed jobs.

    Refused unless the attempt's run has finished red, and unless every named job failed in its
    latest attempt and is an executed test leg (scripts/releases/waiver.py). The record is an
    annotated tag on the attempt's commit, pushed before the rerun starts, so the gates of the
    rerun read it.
    """
    if not reason.strip():
        raise ReleaseRefused("a waiver needs a --reason")
    _refresh_claims(repo, remote)
    matching = [found for found in _outstanding_attempts(repo, remote) if found[0] == version]
    if len(matching) != 1:
        raise ReleaseRefused(f"stable {version} has no outstanding attempt to waive"
                             if not matching else f"stable {version} has more than one outstanding attempt")
    _version, attempt, ref = matching[0]
    commit = _claim_commit(repo, ref)
    listed = _attempt_run(inspect, repository, ref, commit)
    if listed is None:
        raise ReleaseRefused(f"no Stable Release run is listed for {ref}")
    if listed["status"] != "completed":
        raise ReleaseRefused(f"the {ref} run is {listed['status']}; waive only after it has finished")
    run = json.loads(inspect(["gh", "api", f"repos/{repository}/actions/runs/{listed['databaseId']}"]))
    if run.get("conclusion") == "success":
        raise ReleaseRefused(f"the {ref} run is already green; publish it instead")
    try:
        covered = waiver.plan(_run_jobs(inspect, repository, run["id"]), jobs)
    except ValueError as error:
        raise ReleaseRefused(str(error)) from error
    waived_by = inspect(["gh", "api", "user", "--jq", ".login"]).strip()
    message = waiver.record(version=version, attempt=attempt, attempt_ref=ref, run_id=run["id"],
                            run_attempt=run["run_attempt"], jobs=covered, reason=reason.strip(),
                            waived_by=waived_by)
    existing = [parsed[1] for line in _git(repo, "ls-remote", "--tags", remote, f"refs/tags/waived-{ref}-*").splitlines()
                if (parsed := waiver.parse_waiver_ref(line.split("\t")[-1].removeprefix("refs/tags/")))]
    tag = waiver.waiver_ref(ref, max(existing, default=0) + 1)
    _git(repo, "tag", "-f", "-a", tag, f"{ref}^{{commit}}",
         "-m", json.dumps(message, sort_keys=True, separators=(",", ":")))
    try:
        _git(repo, "push", remote, f"refs/tags/{tag}")
    except subprocess.CalledProcessError as error:
        raise _claim_collision(repo, remote, tag, error) from error
    execute(["gh", "run", "rerun", str(run["id"]), "--failed", "--repo", repository])
    return {"version": version, "tag": ref, "waiver": tag, "jobs": covered, "run_url": run.get("html_url", ""),
            "reason": message["reason"], "waived_by": waived_by}


def waive_steps(result: dict) -> str:
    """Say what was waived, where it is recorded, and what happens next."""
    lines = [f"Recorded {result['waiver']} on {result['tag']} (waived by {result['waived_by']}: {result['reason']}):"]
    lines += [f"    {name}" for names in result["jobs"].values() for name in names]
    lines += [f"Rerunning the failed jobs of {result['run_url'] or result['tag'] + ' (run not listed)'}.",
              "The acceptance and final gates of that rerun treat the waived jobs as passed. When the run is",
              f"green, publish as usual: python scripts/release.py publish --version {result['version']} --remote origin"]
    return "\n".join(lines)


def next_steps(result: dict, *, bold: bool = False) -> str:
    """Say what was attempted, where its CI runs, and the one command that publishes it.

    ``bold`` wraps the skipped-tests warning in ANSI bold; the caller decides
    from the terminal, so piped output stays plain.
    """
    version, tag = result["version"], result["tag"]
    actions_url = f"https://github.com/{result['repository']}/actions/workflows/{WORKFLOW}"
    lines = [
        f"Attempting release {tag} for v{version}.",
        "Release CI: " + (result.get("run_url")
                          or f"the run is not listed yet. Find {tag} at {actions_url}"),
    ]
    lanes = result["lanes"]
    left_out = [name for name in lane_set.LEFT_OUT if name not in lanes]
    if left_out:
        effects = "; ".join(lane_set.LEFT_OUT[name] for name in left_out)
        lines.append(f"Not built: {', '.join(left_out)}. {effects[0].upper()}{effects[1:]}.")
    if lane_set.has_bundles(lanes) and not lane_set.advances_desktop(lanes):
        lines.append("This is a partial desktop release: its packages are verified, but the desktop "
                     "update channel and feeds stay on the previous release (they move only when "
                     "windows and macos-arm64 are both built).")
    untested = [name for name in lane_set.NAMES if name not in lanes and name not in lane_set.LEFT_OUT
                and name not in lane_set.DIAGNOSTIC_LANES
                and not (name == "termux-checks" and "termux" not in lanes)]
    if untested:
        warning = f"Not tested: {', '.join(untested)}"
        lines.append(f"\033[1m{warning}\033[0m" if bold else warning)
    lines.append(f"Draft release: {result['url']}")
    if result["autopublish"]:
        lines.append("Edit the notes in the draft release. Autopublish is on: "
                     f"when Release CI is green, v{version} publishes itself.")
    else:
        lines.append("Edit the notes in the draft release. "
                     f"When Release CI is green, to publish v{version}, run:")
        lines.append(f"    python scripts/release.py publish --version {version} --remote origin")
    return "\n".join(lines)


def _abandon_prompt() -> Callable[[str], bool] | None:
    """A y/N prompt, N by default, when a person can answer it; None otherwise.

    ``input`` writes its prompt to stdout when either stream is redirected, so
    both must be terminals for the question to reach a person.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None

    def confirm(ref: str) -> bool:
        try:
            answer = input(f"Abandon {ref} and cut a new attempt? [y/N] ")
        except EOFError:
            return False
        return answer.strip().lower() in {"y", "yes"}

    return confirm


def cmd_release(args) -> None:
    """The ``release`` subcommand: claim, draft, dispatch."""
    from scripts import release as release_script

    try:
        lanes = lane_set.select(only=lane_set.parse_list(args.only), with_=lane_set.parse_list(args.with_lanes) or (),
                                without=lane_set.parse_list(args.without_lanes) or ())
    except ValueError as error:
        raise SystemExit(f"release: {error}") from error
    repo = release_script.REPO_ROOT
    remote = release_script.resolve_push_remote(args.remote)
    repository = release_script.remote_github_repo(remote)
    if not repository:
        raise SystemExit(f"release: remote {remote!r} does not point at a GitHub repository")
    commit = _git(repo, "rev-parse", "--verify", f"{args.commit}^{{commit}}")

    def execute(command: list[str]) -> None:
        completed = subprocess.run(command, cwd=repo, capture_output=True, text=True, encoding="utf-8", check=False)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "release command failed")
        return completed.stdout

    from scripts.releases.versioning import published_stable_identity
    result = release(
        commit, bump=args.bump, repo=repo, remote=remote, repository=repository,
        execute=execute, autopublish=args.autopublish, no_changelog=args.no_changelog,
        lanes=lanes,
        published=published_stable_identity(repository), run_wait=RUN_WAIT_SECONDS,
        confirm_abandon=_abandon_prompt(), inspect=lambda command: _inspect(repo, command),
    )
    print(next_steps(result, bold=sys.stdout.isatty() and "NO_COLOR" not in os.environ))


def cmd_changelog(args) -> None:
    """The ``changelog`` subcommand: print the notes the next draft would carry, claiming nothing."""
    from scripts.releases.versioning import published_stable_identity

    repo, remote, repository = _command_repository(args)
    commit = _git(repo, "rev-parse", "--verify", f"{args.commit}^{{commit}}")
    published = published_stable_identity(repository)
    version = derive_next_version(published=published[0], bump=args.bump)
    tag = attempt_ref(version, next_attempt(version, _claims(repo, remote)))
    print(_changelog(repo, repository, commit=commit, tag=tag, version=version,
                     published=published, no_changelog=False))


def _command_repository(args) -> tuple[Path, str, str]:
    from scripts import release as release_script

    repo = release_script.REPO_ROOT
    remote = release_script.resolve_push_remote(args.remote)
    repository = release_script.remote_github_repo(remote)
    if not repository:
        raise SystemExit(f"release: remote {remote!r} does not point at a GitHub repository")
    return repo, remote, repository


def _execute(repo: Path, command: list[str]) -> None:
    completed = subprocess.run(command, cwd=repo, capture_output=True, text=True, encoding="utf-8", check=False)
    if completed.returncode != 0:
        raise ReleaseRefused(completed.stderr.strip() or "release command failed")


def _inspect(repo: Path, command: list[str]) -> str:
    completed = subprocess.run(command, cwd=repo, capture_output=True, text=True, encoding="utf-8", check=False)
    if completed.returncode != 0:
        raise ReleaseRefused(completed.stderr.strip() or "release inspection failed")
    return completed.stdout


def publish_steps(result: dict) -> str:
    """Say that publication was requested, and where to watch it."""
    version = result["version"]
    lines = [result["report"], ""] if result.get("report") else []
    if result.get("pending"):
        lines.append(f"Accepted {len(result['pending'])} still-running test job(s)"
                     + (f" and {len(result['auto_waived'])} failed" if result.get("auto_waived") else "")
                     + "; they keep running and reporting in the release run, and the notes end with the list.")
    elif result.get("auto_waived"):
        lines.append(f"Accepted {len(result['auto_waived'])} auto-waived test failure(s); "
                     "the release notes end with one line per waived test.")
    lines += [
        f"Requested publication of v{version}.",
        f"Workflow: {result['run_url']}" if result.get("run_url") else "Workflow: the run is not listed yet. Open the Actions tab.",
        "Wait for that workflow to finish. It publishes the draft and moves the stable channel.",
        f"The release page is https://github.com/{result['repository']}/releases/tag/v{version}.",
    ]
    return "\n".join(lines)


def abandon_steps(results: list[dict]) -> str:
    """Say which attempts are cleared and which attempt the next cut takes."""
    version = results[0]["version"]
    lines = []
    for result in results:
        lines.append(f"Cleared {result['tag']}. The marker {result['marker']} records it.")
        lines.extend(f"Cancelled {url}" for url in result.get("cancelled", []))
    _version, last = parse_attempt_ref(results[-1]["tag"])
    lines.append(f"v{version} is not spent. The next cut is rc.{last + 1}-v{version}.")
    return "\n".join(lines)


def cmd_publish(args) -> None:
    repo, remote, repository = _command_repository(args)
    from scripts.releases.versioning import published_stable_version

    def inspect(command: list[str]) -> str:
        return _inspect(repo, command)

    result = publish(args.version, repository=repository,
                     dispatch=lambda command: _execute(repo, command),
                     inspect=inspect,
                     head_version=lambda: published_stable_version(repository),
                     repo=repo, remote=remote, accept_waived=args.accept_waived,
                     accept_pending=args.accept_pending,
                     state=lambda: failure_state(args.version, repository=repository, inspect=inspect,
                                                 repo=repo, remote=remote))
    listed = _inspect(repo, [
        "gh", "run", "list", "--repo", repository, "--workflow", "stable-release-publication.yml",
        "--json", "databaseId,url,headBranch,status", "--limit", "1",
    ])
    print(publish_steps({**result, "run_url": _latest_run(listed)}))


def cmd_abandon(args) -> None:
    repo, remote, repository = _command_repository(args)
    result = abandon(args.version, repo=repo, remote=remote, repository=repository,
                     execute=lambda command: _execute(repo, command),
                     inspect=lambda command: _inspect(repo, command))
    print(abandon_steps(result))


def cmd_waive(args) -> None:
    repo, remote, repository = _command_repository(args)
    result = waive(args.version, args.job, args.reason, repo=repo, remote=remote, repository=repository,
                   execute=lambda command: _execute(repo, command),
                   inspect=lambda command: _inspect(repo, command))
    print(waive_steps(result))


def _retry_claim(args, repo: Path, remote: str) -> tuple[str, str, frozenset, str]:
    """The claim a retry targets: ``(claim tag, commit, lanes, policy)``, read from its tag."""
    _refresh_claims(repo, remote)
    if args.tag:
        claim_tag = args.tag
        _git(repo, "fetch", remote, f"+refs/tags/{claim_tag}:refs/tags/{claim_tag}")
        commit = _claim_commit(repo, claim_tag)
        if not stable.is_canary_claim(claim_tag):
            raise ReleaseRefused("--tag takes a canary claim; retry a stable attempt with --version")
        metadata = stable.stamped_claim(_git(repo, "tag", "-l", claim_tag, "--format=%(contents)"),
                                        tag=claim_tag, commit=commit)
        return claim_tag, commit, frozenset(metadata["lanes"]), "canary"
    matching = [found for found in _outstanding_attempts(repo, remote) if found[0] == args.version]
    if len(matching) != 1:
        raise ReleaseRefused(f"stable {args.version} has no single outstanding attempt to retry")
    version, attempt, claim_tag = matching[0]
    commit = _claim_commit(repo, claim_tag)
    metadata = stable._claim_metadata(_git(repo, "tag", "-l", claim_tag, "--format=%(contents)"),
                                      version=version, attempt=attempt, commit=commit)
    return claim_tag, commit, frozenset(metadata["lanes"]), "stable"


def _require_reviewed_test_ref(repo: Path, remote: str, test_ref: str) -> None:
    """Only reviewed code can feed a release run: ``test_ref`` must be on the remote's default
    branch (merged), because the overlay's tests run in release jobs that save caches."""
    branch = stable.CONTROLLER_BRANCH
    source = _git(repo, "rev-parse", "--verify", f"{test_ref}^{{commit}}")
    _git(repo, "fetch", "--quiet", remote, f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}")
    merged = subprocess.run(["git", "merge-base", "--is-ancestor", source, f"refs/remotes/{remote}/{branch}"],
                            cwd=repo, capture_output=True, check=False, timeout=120).returncode == 0
    if not merged:
        raise ValueError(f"--test-ref {test_ref} ({source[:12]}) is not on {remote}/{branch}: only reviewed code "
                         "can feed a release run. Merge the test fix first; a maintainer who reviewed it can "
                         "pass --allow-unmerged-test-ref")


def _push_overlay(repo: Path, remote: str, commit: str, label: str, test_ref: str,
                  paths, *, allow_unmerged: bool = False) -> tuple[str, str]:
    """Make ``commit`` with tests from ``test_ref`` and push it as tag ``retest-<label>-<k>``."""
    from scripts.releases import resume

    if not allow_unmerged:
        _require_reviewed_test_ref(repo, remote, test_ref)
    with tempfile.TemporaryDirectory() as directory:
        overlay = resume.make_overlay(repo, commit, test_ref, paths, index_file=str(Path(directory) / "index"))
    existing = [line.split("\t")[-1].removeprefix("refs/tags/") for line in
                _git(repo, "ls-remote", "--tags", remote, f"refs/tags/retest-{label}-*").splitlines()]
    ref = resume.retest_ref(label, existing)
    _git(repo, "tag", ref, overlay)
    _git(repo, "push", remote, f"refs/tags/{ref}")
    return overlay, ref


def cmd_test_overlay(args) -> None:
    """The ``test-overlay`` subcommand: a candidate with fixed tests, for a hand-dispatched install-e2e.

    The same overlay ``retry --test-ref`` feeds a stable retry; install-e2e.yml's
    ``tested-commit`` input takes it and refuses anything but tests/ changes on ``--commit``.
    """
    repo, remote, repository = _command_repository(args)
    try:
        commit = _git(repo, "rev-parse", "--verify", f"{args.commit}^{{commit}}")
        overlay, ref = _push_overlay(repo, remote, commit, commit[:12], args.test_ref, args.test_path or (),
                                     allow_unmerged=args.allow_unmerged_test_ref)
    except (ValueError, subprocess.CalledProcessError) as error:
        raise ReleaseRefused(str(error)) from error
    print(f"Test overlay {overlay} ({ref}): {commit[:12]} with tests from {args.test_ref}.")
    print(f"Rerun legs: gh workflow run install-e2e.yml --ref main --repo {repository} "
          f"-f commit={commit} -f tested-commit={overlay} -f route=<leg name fragment>")


def cmd_retry(args) -> None:
    """The ``retry`` subcommand: a new run of the same claim at main's CI code (scripts/releases/resume.py)."""
    from scripts.releases import resume

    repo, remote, repository = _command_repository(args)

    def inspect(command: list[str]) -> str:
        return _inspect(repo, command)

    try:
        claim_tag, commit, lanes, policy = _retry_claim(args, repo, remote)
        chosen, newest = resume.preview(inspect, repository, claim_tag, lanes, policy, start=args.start,
                                        reuse_run=args.reuse_run, rerun=args.rerun or ())
        resume.require_overlay_consumer(chosen, args.test_ref or "")
        overlay = ref = ""
        if args.test_ref:
            overlay, ref = _push_overlay(repo, remote, commit, claim_tag, args.test_ref, args.test_path or (),
                                         allow_unmerged=args.allow_unmerged_test_ref)
    except ValueError as error:
        raise ReleaseRefused(str(error)) from error
    print(f"Retrying {claim_tag} ({commit[:12]}) from {args.start}, reusing run {newest} and earlier runs.")
    print(resume.describe(chosen))
    if overlay:
        print(f"Source test callers check out {overlay} ({ref}): {commit[:12]} with tests from {args.test_ref}.")
    _execute(repo, resume.dispatch_command(repository, claim_tag, start=args.start, reuse_run=args.reuse_run,
                                           rerun=args.rerun or (), test_commit=overlay))
    print(f"Dispatched. Watch: https://github.com/{repository}/actions/workflows/{WORKFLOW}")
