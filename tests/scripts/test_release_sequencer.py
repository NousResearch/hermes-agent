"""Stable publication is ordered, held by default, and idempotent.

A green draft publishes when it opted into autopublish, or when a later green
release needs it resolved. A running older claim blocks only the versions above
it; already-resolvable older green claims still make progress.
"""
import hashlib
import json
import subprocess

import pytest
from datetime import UTC

from tests.scripts.test_release_r2 import r2_server


def _claims(*rows):
    return [dict(version=version, state=state, autopublish=autopublish)
            for version, state, autopublish in rows]


def _flips(steps):
    return [step["flip"] for step in steps if "flip" in step]


def test_a_sole_green_draft_waits_without_autopublish():
    from scripts.releases.sequencer import plan

    assert plan(_claims(("0.21.5", "green", False)), head="0.21.4") == []


def test_autopublish_flips_the_current_green_release():
    from scripts.releases.sequencer import plan

    steps = plan(_claims(("0.21.5", "green", True)), head="0.21.4")
    assert _flips(steps) == ["0.21.5"]
    assert steps[-1] == {"advance": "0.21.5"}


def test_a_newer_green_release_flushes_the_older_waiting_draft():
    from scripts.releases.sequencer import plan

    steps = plan(_claims(
        ("0.21.5", "green", False),
        ("0.21.6", "green", False),
    ), head="0.21.4")

    assert _flips(steps) == ["0.21.5", "0.21.6"]
    assert steps == [
        {"flip": "0.21.5"}, {"advance": "0.21.5"},
        {"flip": "0.21.6"}, {"advance": "0.21.6"},
    ]


def test_a_running_newer_claim_does_not_flush_a_held_draft():
    from scripts.releases.sequencer import plan

    steps = plan(_claims(
        ("0.21.5", "green", False),
        ("0.21.6", "running", False),
        ("0.21.7", "green", True),
    ), head="0.21.4")

    assert steps == []
    assert plan(_claims(
        ("0.21.5", "running", False),
        ("0.21.6", "green", True),
    ), head="0.21.4") == []
    assert plan(_claims(
        ("0.21.5", "green", False),
        ("0.21.6", "published", False),
    ), head="0.21.4") == []


def test_unstarted_claim_waits_for_its_grace_period_before_burning():
    from datetime import datetime, timedelta, timezone

    from scripts.releases.sequencer import classify_runs

    claimed = datetime(2026, 9, 22, 1, 0, tzinfo=UTC)
    assert classify_runs([], claimed_at=claimed, now=claimed + timedelta(minutes=59)) == (
        "running", None,
    )
    assert classify_runs([], claimed_at=claimed, now=claimed + timedelta(hours=1)) == (
        "burned", None,
    )


def test_failed_run_retries_twice_before_burning():
    from scripts.releases.sequencer import classify_runs, retry_due

    failed = {"id": 42, "status": "completed", "conclusion": "failure", "run_attempt": 1}
    state, retry = classify_runs([failed])
    assert state == "running"
    assert retry is not None
    assert retry_due([{"version": "0.21.5", "state": state, "retry": retry}]) == [{
        "version": "0.21.5", "run_id": 42, "attempt": 2,
    }]
    newer = dict(retry)
    newer["run_id"] = 43
    assert retry_due([
        {"version": "0.21.5", "state": state, "retry": retry},
        {"version": "0.21.6", "state": state, "retry": newer},
    ]) == [{"version": "0.21.5", "run_id": 42, "attempt": 2}]
    failed["run_attempt"] = 2
    state, retry = classify_runs([failed])
    assert retry_due([{"version": "0.21.5", "state": state, "retry": retry}])[0]["attempt"] == 3
    failed["run_attempt"] = 3
    assert classify_runs([failed]) == ("burned", None)


@pytest.mark.parametrize(("attempt", "reruns"), [(1, True), (3, False)])
def test_the_pass_that_observes_a_failure_reruns_it_unless_burned(attempt, reruns):
    """No cron re-wakes the reconciler, so the failure event's own pass must rerun."""
    from datetime import datetime, timezone

    from scripts.releases.sequencer import reconcile

    commit = "a" * 40
    tags = {"rc.1-v0.21.5": ("1" * 40, commit, _claim_message("0.21.5", 1, commit))}
    failed = {
        "id": 42, "status": "completed", "conclusion": "failure", "run_attempt": attempt,
        # Completed this instant: the pass observing the failure event.
        "updated_at": datetime.now(UTC).isoformat(),
        "head_branch": "rc.1-v0.21.5", "head_sha": commit,
    }
    # Attempt 1 inspects jobs and reruns a flaky E2E failure; attempt 3 is already exhausted
    # and must not even query the jobs API (run_jobs=None keeps _discover_run strict).
    flaky_jobs = (
        [{"id": 9001, "name": "Full CI pipeline / Python tests / e2e", "conclusion": "failure",
          "steps": [{"name": "Run e2e", "conclusion": "failure"}]},
         {"id": 9002, "name": "Full CI pipeline / All required checks pass (v2)", "conclusion": "failure"},
         {"id": 9003, "name": "All release acceptance checks pass", "conclusion": "failure"},
         {"id": 9004, "name": "Stable release is green", "conclusion": "failure"}]
        if reruns else None
    )
    discover_run = _discover_run(tags, workflow_runs=[failed], run_jobs=flaky_jobs)
    posted = []

    def run(argv):
        if argv[:4] == ["gh", "api", "--method", "POST"]:
            posted.append(argv[-1])
            return ""
        if argv == ["gh", "api", "repos/example/project/actions/runs/42"]:
            return json.dumps({"id": 42, "run_attempt": attempt + 1, "status": "queued"})
        return discover_run(argv)

    steps = reconcile({"GITHUB_REPOSITORY": "example/project"}, run=run,
                      read_head=lambda: None, advance_head=lambda record: None)
    if reruns:
        assert posted == ["repos/example/project/actions/runs/42/rerun-failed-jobs"]
        assert steps == [{"retry": "0.21.5", "attempt": 2}]
    else:
        assert posted == []
        assert steps == []


def test_a_succeeded_run_is_green_only_with_its_draft():
    from scripts.releases.sequencer import classify_final_release, classify_runs

    succeeded = {"id": 9, "status": "completed", "conclusion": "success", "run_attempt": 1}
    assert classify_runs([succeeded], has_draft=True) == ("green", None)
    # The tool is the only thing that deletes drafts; a missing draft after
    # success is an error, not an inferred abandonment.
    with pytest.raises(ValueError, match="without a draft"):
        classify_runs([succeeded], has_draft=False)
    draft = {"id": 9, "tag_name": "rc.1-v0.21.5", "draft": True, "prerelease": False}
    assert classify_final_release("v0.21.5", "rc.1-v0.21.5", draft) == ("green", True)


def test_a_burned_claim_is_spent_and_skipped():
    from scripts.releases.sequencer import classify_final_release, plan

    assert classify_final_release("v0.21.5", "v0.21.5-rc", None) == ("burned", False)

    steps = plan(_claims(
        ("0.21.5", "burned", False),
        ("0.21.6", "green", True),
    ), head="0.21.4")

    assert _flips(steps) == ["0.21.6"]
    assert steps[-1] == {"advance": "0.21.6"}


def test_advances_each_published_version_and_ignores_a_later_burned_claim():
    from scripts.releases.sequencer import plan

    assert plan(_claims(
        ("0.21.5", "published", False),
        ("0.21.6", "published", False),
    ), head="0.21.4") == [
        {"advance": "0.21.5"},
        {"advance": "0.21.6"},
    ]
    assert plan(_claims(
        ("0.21.5", "green", False),
        ("0.21.6", "burned", False),
    ), head="0.21.4") == []


def test_explicit_publish_uses_the_same_oldest_first_plan():
    from scripts.releases.sequencer import plan

    assert plan(_claims(
        ("0.21.5", "green", False),
        ("0.21.6", "green", False),
    ), head="0.21.4", requested_version="0.21.6") == [
        {"flip": "0.21.5"},
        {"advance": "0.21.5"},
        {"flip": "0.21.6"},
        {"advance": "0.21.6"},
    ]


def test_published_history_at_or_below_the_head_is_an_idempotent_noop():
    from scripts.releases.sequencer import plan

    assert plan(_claims(
        ("0.21.4", "published", False),
        ("0.21.5", "green", False),
    ), head="0.21.4") == []


def test_an_unpublished_claim_below_the_head_is_refused():
    from scripts.releases.sequencer import plan

    with pytest.raises(ValueError, match="backwards"):
        plan(_claims(("0.21.4", "green", True)), head="0.21.5")


def _claim_message(version, attempt, commit, *, autopublish=False,
                   epoch=1_790_000_000):
    return {"schema": 1, "version": version, "attempt": attempt, "commit": commit,
            "autopublish": autopublish, "skipBundles": False, "skipTests": False,
            "claimEpoch": epoch}


def _final_message(version, attempt, commit, *, release_id, epoch=1_790_000_000):
    claim_tag = f"rc.{attempt}-v{version}"
    return {
        "schema": 1, "version": version, "commit": commit,
        "autopublish": False, "claimEpoch": epoch, "claimTag": claim_tag,
        "claimTagObject": "1" * 40, "releaseId": release_id,
        "candidateManifestSha256": "a" * 64, "dockerManifestDigest": "sha256:" + "b" * 64,
        "archive": f"releases/tag/{claim_tag}/",
    }


def _discover_run(tags, releases=(), workflow_runs=(), *, run_jobs=None, job_logs=None):
    from urllib.parse import parse_qs, urlsplit

    def run(argv):
        if argv[:2] == ["git", "fetch"]:
            return ""
        if argv[:3] == ["git", "ls-remote", "--tags"]:
            # git lists refs sorted by name (rc.10 sorts before rc.2).
            return "\n".join(
                f"{sha}\trefs/tags/{tag}\n{commit}\trefs/tags/{tag}^{{}}"
                for tag, (sha, commit, _message) in sorted(tags.items())
            )
        if argv[:2] == ["git", "rev-parse"]:
            return tags[argv[-1].removeprefix("refs/tags/")][0]
        if argv[:3] == ["git", "cat-file", "-t"]:
            return "tag"
        if argv[:3] == ["git", "cat-file", "-p"]:
            message = next(m for s, _c, m in tags.values() if s == argv[3])
            return f"tagger Fixture <fixture@example.test> {message['claimEpoch']} +0000\n"
        if argv[:3] == ["git", "tag", "-l"]:
            return json.dumps(tags[argv[3]][2])
        if argv[:4] == ["gh", "api", "--paginate", "--slurp"]:
            if "/releases?" in argv[-1]:
                return json.dumps([list(releases)])
            return json.dumps([{"workflow_runs": list(workflow_runs)}])
        if len(argv) == 3 and argv[:2] == ["gh", "api"]:
            endpoint = argv[2]
            if run_jobs is not None and "/actions/runs/" in endpoint and "/jobs?" in endpoint:
                parsed = urlsplit(endpoint)
                run_id = int(parsed.path.split("/actions/runs/")[1].split("/")[0])
                items = run_jobs[run_id] if isinstance(run_jobs, dict) else list(run_jobs)
                qs = parse_qs(parsed.query)
                per_page = int(qs.get("per_page", ["25"])[0])
                page = int(qs.get("page", ["1"])[0])
                start = (page - 1) * per_page
                return json.dumps({"total_count": len(items), "jobs": items[start:start + per_page]})
            if job_logs is not None and "/actions/jobs/" in endpoint and endpoint.endswith("/logs"):
                job_id = int(endpoint.split("/actions/jobs/")[1].split("/")[0])
                if job_id in job_logs:
                    value = job_logs[job_id]
                    if isinstance(value, BaseException):
                        raise value
                    return value
        raise AssertionError(argv)

    return run


def test_discover_reads_an_attempt_ref_and_keeps_the_version():
    from scripts.releases.sequencer import discover

    commit = "a" * 40
    tags = {
        "rc.2-v0.21.5": ("1" * 40, commit, _claim_message("0.21.5", 2, commit)),
        "v0.21.5": ("2" * 40, commit,
                    _final_message("0.21.5", 2, commit, release_id=7)),
    }
    releases = [{
        "id": 7, "tag_name": "v0.21.5", "draft": False, "prerelease": False,
        "published_at": "2026-09-22T01:00:00Z",
    }]
    records = discover("example/project", _discover_run(tags, releases=releases))
    assert records[0]["version"] == "0.21.5"
    assert records[0]["claim_tag"] == "rc.2-v0.21.5"
    assert records[0]["state"] == "published"
    assert records[0]["claim_epoch"] == 1_790_000_000


def test_a_marker_ref_clears_the_attempt():
    from scripts.releases.sequencer import discover

    commit = "a" * 40
    tags = {
        "rc.1-v0.21.5": ("1" * 40, commit, _claim_message("0.21.5", 1, commit)),
        "abandoned-rc.1-v0.21.5": ("2" * 40, commit, {}),
    }
    failed = {
        "id": 42, "status": "completed", "conclusion": "failure",
        "run_attempt": 1, "updated_at": "2026-09-22T01:14:59Z",
        "head_branch": "rc.1-v0.21.5", "head_sha": commit,
    }
    records = discover("example/project",
                       _discover_run(tags, workflow_runs=[failed]))
    assert records[0]["state"] == "burned"


def test_abandoned_attempts_before_a_later_winner_are_burned_not_compared_to_the_final_tag():
    """v0.21.6's shape: rc.1-3 abandoned, rc.4 won and became v0.21.6. The final tag names
    rc.4; the abandoned predecessors sit at other commits and must reconcile as burned
    instead of crashing every later pass with "v0.21.6 points at a different commit"."""
    from scripts.releases.sequencer import discover

    commits = {n: str(n) * 40 for n in (1, 2, 3, 4)}
    tags = {}
    for n, commit in commits.items():
        tags[f"rc.{n}-v0.21.6"] = (f"{n}a".ljust(40, "0"), commit,
                                   _claim_message("0.21.6", n, commit, epoch=1_790_000_000 + n))
        if n < 4:
            tags[f"abandoned-rc.{n}-v0.21.6"] = (f"{n}b".ljust(40, "0"), commit, {})
    final = _final_message("0.21.6", 4, commits[4], release_id=9, epoch=1_790_000_004)
    final["claimTagObject"] = tags["rc.4-v0.21.6"][0]  # the final tag binds the winning claim's object
    tags["v0.21.6"] = ("f" * 40, commits[4], final)
    releases = [{"id": 9, "tag_name": "v0.21.6", "draft": False, "prerelease": False,
                 "published_at": "2026-10-08T11:51:57Z"}]
    records = {r["claim_tag"]: r for r in discover("example/project", _discover_run(tags, releases=releases))}
    assert {tag: r["state"] for tag, r in records.items()} == {
        "rc.1-v0.21.6": "burned", "rc.2-v0.21.6": "burned", "rc.3-v0.21.6": "burned",
        "rc.4-v0.21.6": "published",
    }


def test_a_tenth_attempt_is_the_version_s_record_not_the_ninth():
    """git sorts rc.10 between rc.1 and rc.2; discover orders attempts numerically so the
    newest attempt is last and reconcile hands IT (not rc.9) to publish."""
    from scripts.releases.sequencer import discover

    tags = {}
    for n in range(1, 11):
        commit = f"{n:x}".rjust(40, "c")
        tags[f"rc.{n}-v0.21.7"] = (f"{n:x}".rjust(40, "a"), commit,
                                   _claim_message("0.21.7", n, commit, epoch=1_790_000_000 + n))
        if n < 10:
            tags[f"abandoned-rc.{n}-v0.21.7"] = (f"{n:x}".rjust(40, "b"), commit, {})
    green = {"id": 77, "status": "completed", "conclusion": "success", "run_attempt": 1,
             "updated_at": "2026-10-11T01:00:00Z", "head_branch": "rc.10-v0.21.7",
             "head_sha": tags["rc.10-v0.21.7"][1]}
    draft = {"id": 11, "tag_name": "rc.10-v0.21.7", "draft": True, "prerelease": False}
    records = discover("example/project", _discover_run(tags, releases=[draft], workflow_runs=[green]))
    assert [r["attempt"] for r in records] == list(range(1, 11))
    newest = {r["version"]: r for r in records}["0.21.7"]
    assert (newest["claim_tag"], newest["state"], newest["release_id"]) == ("rc.10-v0.21.7", "green", 11)


def test_a_same_commit_retry_after_an_abandoned_attempt_publishes():
    """rc.1 abandoned, rc.2 re-cut at the SAME commit wins: rc.1 is burned (its marker), not
    compared against v0.21.6's metadata, which names rc.2."""
    from scripts.releases.sequencer import discover

    commit = "a" * 40
    tags = {
        "rc.1-v0.21.6": ("1" * 40, commit, _claim_message("0.21.6", 1, commit, epoch=1_790_000_001)),
        "abandoned-rc.1-v0.21.6": ("3" * 40, commit, {}),
        "rc.2-v0.21.6": ("2" * 40, commit, _claim_message("0.21.6", 2, commit, epoch=1_790_000_002)),
    }
    final = _final_message("0.21.6", 2, commit, release_id=9, epoch=1_790_000_002)
    final["claimTagObject"] = "2" * 40
    tags["v0.21.6"] = ("f" * 40, commit, final)
    releases = [{"id": 9, "tag_name": "v0.21.6", "draft": False, "prerelease": False,
                 "published_at": "2026-10-08T11:51:57Z"}]
    records = discover("example/project", _discover_run(tags, releases=releases))
    assert [(r["claim_tag"], r["state"]) for r in records] == [
        ("rc.1-v0.21.6", "burned"), ("rc.2-v0.21.6", "published")]


def test_a_final_tag_at_another_commit_than_a_live_attempt_is_still_refused():
    """Only an abandoned attempt is exempt: a NON-abandoned attempt whose version's final tag
    points elsewhere is a real inconsistency and keeps failing loudly."""
    from scripts.releases.sequencer import discover

    tags = {
        "rc.1-v0.21.6": ("1a".ljust(40, "0"), "1" * 40, _claim_message("0.21.6", 1, "1" * 40)),
        "v0.21.6": ("f" * 40, "2" * 40, _final_message("0.21.6", 2, "2" * 40, release_id=9)),
    }
    with pytest.raises(ValueError, match="points at a different commit than rc.1-v0.21.6"):
        discover("example/project", _discover_run(tags))


def test_two_outstanding_attempts_are_refused_across_versions():
    from scripts.releases.sequencer import discover

    commit = "a" * 40
    tags = {
        "rc.1-v0.21.5": ("1" * 40, commit, _claim_message("0.21.5", 1, commit)),
        "rc.1-v0.22.0": ("2" * 40, commit, _claim_message("0.22.0", 1, commit)),
    }
    with pytest.raises(ValueError, match="more than one outstanding attempt"):
        discover("example/project", _discover_run(tags))


def _sequencer_fixture(*versions, manifest_digest, docker_digest="sha256:" + "b" * 64,
                       drafts_on_claim_tag=False, skip_bundles=False, final_tags=True, lanes=None):
    """Two green claims with their final tags; releases start as drafts.

    final_tags=False is a fresh green claim: no receipt tag yet, the draft on
    the attempt ref, and one successful Stable Release run.
    """
    commit = "a" * 40
    tags = {}
    releases = []
    workflow_runs = []
    for index, version in enumerate(versions, start=1):
        claim_tag, tag = f"rc.1-v{version}", f"v{version}"
        claim_object, final_object = str(index) * 40, str(index + 2) * 40
        claim = {
            "schema": 1, "version": version, "attempt": 1, "commit": commit,
            "autopublish": False, "skipBundles": skip_bundles, "skipTests": False,
            "claimEpoch": 1_790_000_000 + index,
        }
        if lanes is not None:
            claim = {**{k: v for k, v in claim.items() if not k.startswith("skip")}, "lanes": sorted(lanes)}
        final = {
            "schema": 1, "version": version, "commit": commit,
            "autopublish": False, "claimEpoch": claim["claimEpoch"],
            "claimTag": claim_tag, "claimTagObject": claim_object,
            "releaseId": index,
            "candidateManifestSha256": manifest_digest,
            "dockerManifestDigest": docker_digest,
            "archive": f"releases/tag/{claim_tag}/",
        }
        tags[claim_tag] = (claim_object, commit, claim)
        if final_tags:
            tags[tag] = (final_object, commit, final)
        else:
            workflow_runs.append({"id": 100 + index, "run_attempt": 1, "status": "completed",
                                  "conclusion": "success", "head_branch": claim_tag,
                                  "head_sha": commit})
        releases.append({
            "id": index, "tag_name": claim_tag if drafts_on_claim_tag or not final_tags else tag,
            "draft": True, "prerelease": False, "published_at": None,
            "body": "notes",
        })

    def rev_parse(argv):
        # git fails for a tag that does not exist (a fresh claim has no receipt yet).
        name = argv[-1].removeprefix("refs/tags/")
        if name not in tags:
            raise subprocess.CalledProcessError(128, argv)
        return tags[name][0]

    def create_tag(argv):
        # A new receipt records the message the code wrote; a repeated one keeps its own.
        tag = argv[argv.index("-a") + 1]
        message = tags[tag][2] if tag in tags else json.loads(argv[argv.index("-m") + 1])
        tags[tag] = (str(len(tags)) * 40, argv[argv.index("-a") + 2], message)
        return ""

    def run(argv):
        if argv[:2] == ["git", "fetch"]:
            return ""
        if argv[:3] == ["git", "ls-remote", "--tags"]:
            # git lists refs sorted by name (rc.10 sorts before rc.2).
            return "\n".join(
                f"{sha}\trefs/tags/{tag}\n{target}\trefs/tags/{tag}^{{}}"
                for tag, (sha, target, _message) in sorted(tags.items())
            )
        if argv[:2] == ["git", "ls-remote"]:
            lines = []
            for ref in argv[2:]:
                name = ref.removeprefix("refs/tags/").removesuffix("^{}")
                entry = tags.get(name)
                sha, target = (entry[0], entry[1]) if entry else ("", "")
                if sha:
                    lines.append(f"{sha}\t{ref}")
                    if ref.endswith("^{}"):
                        lines[-1] = f"{target}\t{ref}"
            return "\n".join(lines)
        if argv[:2] == ["git", "rev-parse"]:
            return rev_parse(argv)
        if argv[:3] == ["git", "cat-file", "-t"]:
            return "tag"
        if argv[:3] == ["git", "cat-file", "-p"]:
            epoch = next(message["claimEpoch"] for object_id, _target, message in tags.values()
                         if object_id == argv[3])
            return f"tagger Fixture <fixture@example.test> {epoch} +0000\n"
        if argv[:3] == ["git", "tag", "-l"]:
            return json.dumps(tags[argv[3]][2])
        if "tag" in argv and "-a" in argv:
            return create_tag(argv)
        if argv[0] == "git" and "push" in argv:
            return ""
        if argv[:3] == ["docker", "buildx", "imagetools"]:
            return json.dumps(docker_digest)
        if argv[:4] == ["gh", "api", "--paginate", "--slurp"]:
            if "/releases?" in argv[-1]:
                return json.dumps([releases])
            return json.dumps([{"workflow_runs": workflow_runs}])
        if argv[:3] == ["gh", "api", "--method"]:
            release = next(row for row in releases if row["id"] == int(argv[4].rsplit("/", 1)[1]))
            for _flag, value in zip(argv[5::2], argv[6::2]):
                name, _, raw = value.partition("=")
                if name == "tag_name":
                    release["tag_name"] = raw
                elif name == "draft":
                    release["draft"] = raw == "true"
                    if not release["draft"]:
                        release["published_at"] = "2026-09-22T01:00:00Z"
                elif name == "body":
                    release["body"] = raw
                elif name == "prerelease":
                    release["prerelease"] = raw == "true"
            return "{}"
        if argv[:2] == ["gh", "api"] and "/releases/" in argv[2]:
            release = next(row for row in releases if row["id"] == int(argv[2].rsplit("/", 1)[1]))
            return json.dumps(release)
        raise AssertionError(argv)

    return tags, releases, run


def test_reconcile_discovers_custody_flips_then_advances_oldest_first():
    from scripts.releases.sequencer import reconcile

    manifest_digest = hashlib.sha256(b"m").hexdigest()
    _tags, releases, run = _sequencer_fixture("0.21.5", "0.21.6", manifest_digest=manifest_digest)
    events = []
    archive_keys = []
    head = ["0.21.4"]

    def read_archive(key):
        archive_keys.append(key)
        return b"m"

    def advance(record):
        events.append(("advance", record["tag"]))
        head[0] = record["version"]

    steps = reconcile(
        {"GITHUB_REPOSITORY": "example/project", "REQUESTED_VERSION": "0.21.6"},
        run=run, read_head=lambda: head[0], advance_head=advance,
        read_archive=read_archive,
    )

    assert steps == [
        {"flip": "0.21.5"}, {"advance": "0.21.5"},
        {"flip": "0.21.6"}, {"advance": "0.21.6"},
    ]
    assert events == [
        ("advance", "v0.21.5"), ("advance", "v0.21.6"),
    ]
    # Each pass hashes the manifest from its own attempt archive path.
    assert archive_keys == [
        "releases/tag/rc.1-v0.21.5/release-candidates.json",
        "releases/tag/rc.1-v0.21.6/release-candidates.json",
    ]
    for release, version in zip(releases, ("0.21.5", "0.21.6")):
        assert release["tag_name"] == f"v{version}" and release["draft"] is False


def test_a_fresh_flip_advances_the_head_with_the_receipt_it_just_wrote():
    """The normal publish: no receipt tag when discover() runs, flip and advance in one pass.

    discover() records no receipt digests for a claim without its final tag, so
    the advance must see the ones publish_attempt() just wrote. Otherwise the
    channel advance compares the archive digest against None and every
    first-pass publish fails after making the release public (0.21.7).
    """
    from scripts.releases.sequencer import reconcile

    manifest_digest = hashlib.sha256(b"m").hexdigest()
    docker_digest = "sha256:" + "c" * 64
    tags, releases, run = _sequencer_fixture(
        "0.21.5", manifest_digest=manifest_digest, docker_digest=docker_digest, final_tags=False)
    assert "v0.21.5" not in tags
    head = ["0.21.4"]
    advanced = []

    def advance(record):
        advanced.append({key: record[key] for key in (
            "tag", "candidate_manifest_sha256", "docker_manifest_digest")})
        head[0] = record["version"]

    steps = reconcile(
        {"GITHUB_REPOSITORY": "example/project", "REQUESTED_VERSION": "0.21.5"},
        run=run, read_head=lambda: head[0], advance_head=advance,
        read_archive=lambda _key: b"m",
    )

    assert steps == [{"flip": "0.21.5"}, {"advance": "0.21.5"}]
    assert advanced == [{"tag": "v0.21.5", "candidate_manifest_sha256": manifest_digest,
                         "docker_manifest_digest": docker_digest}]
    assert tags["v0.21.5"][2]["candidateManifestSha256"] == manifest_digest
    assert releases[0]["tag_name"] == "v0.21.5" and releases[0]["draft"] is False


def test_the_store_release_joins_the_pass_after_the_aliases_move(monkeypatch):
    from scripts.releases import channel_releases, docker, sequencer, store

    manifest = json.dumps({"files": [{"path": "Store-Product-win.msixbundle"}]}).encode()
    manifest_digest = hashlib.sha256(manifest).hexdigest()
    _tags, _releases, run = _sequencer_fixture(
        "0.21.5", manifest_digest=manifest_digest, drafts_on_claim_tag=True)
    events = []
    head = ["0.21.4"]
    monkeypatch.setattr(
        channel_releases, "advance_stable",
        lambda env, record, root: (head.append(record["version"]),
                                   events.append(("feed", record["version"]))))
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: head[-1])
    monkeypatch.setattr(
        docker, "promote_stable",
        lambda claim_tag, digest, release_tag: events.append(("aliases", claim_tag, release_tag)))
    seen = []
    monkeypatch.setattr(
        store, "release_from_env",
        lambda env, manifest: seen.append((env, manifest)) or events.append(("store",)))

    steps = sequencer.reconcile(
        {"GITHUB_REPOSITORY": "example/project", "MS_STORE_PRODUCT_ID": "9NTEST"},
        run=run, read_head=lambda: head[-1], advance_head=None,
        read_archive=lambda _key: manifest,
    )

    assert steps == [{"advance": "0.21.5"}]
    assert events == [("feed", "0.21.5"), ("aliases", "rc.1-v0.21.5", "v0.21.5"), ("store",)]
    # The Store releases the draft named by the receipt-bound archived manifest.
    assert seen[0][0]["MS_STORE_PRODUCT_ID"] == "9NTEST"
    assert seen[0][1] == json.loads(manifest)


@pytest.mark.parametrize("recovery_head", ["0.21.5", "0.21.6"])
def test_store_release_recovers_after_alias_movement_without_rewinding_channels(monkeypatch, recovery_head):
    from scripts.releases import channel_releases, docker, sequencer, store
    from tests.scripts.test_release_store import STORE_FILE, _Api

    manifest = json.dumps({"files": [{"path": STORE_FILE}]}).encode()
    _tags, _releases, run = _sequencer_fixture(
        "0.21.5", manifest_digest=hashlib.sha256(manifest).hexdigest(), drafts_on_claim_tag=True)
    head = ["0.21.4"]
    events = []
    api = _Api()
    release_from_env = store.release_from_env
    env = {"GITHUB_REPOSITORY": "example/project", "MS_STORE_PRODUCT_ID": "9NTEST",
           "MS_STORE_TENANT_ID": "T", "MS_STORE_CLIENT_ID": "C", "MS_STORE_CLIENT_SECRET": "S"}

    def advance(_env, record, _root):
        head[0] = record["version"]
        events.append("feed")

    def interrupt_after_aliases(*_args):
        events.append("aliases")
        raise KeyboardInterrupt("cancelled after aliases moved")

    def release_store(environment, candidate):
        events.append("store")
        return release_from_env(environment, candidate, run=api)

    monkeypatch.setattr(channel_releases, "advance_stable", advance)
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: head[0])
    monkeypatch.setattr(docker, "promote_stable", interrupt_after_aliases)
    # The interrupted promotion had already moved the aliases.
    monkeypatch.setattr(docker, "stable_alias_digest", lambda: "sha256:" + "b" * 64)
    monkeypatch.setattr(docker, "stable_desktop_alias_behind", lambda _tag: False)
    monkeypatch.setattr(store, "release_from_env", release_store)
    with pytest.raises(KeyboardInterrupt, match="after aliases moved"):
        sequencer.reconcile(env, run=run, read_head=lambda: head[0], read_archive=lambda _key: manifest)
    assert head[0] == "0.21.5" and events == ["feed", "aliases"]
    assert api.mode == "Manual" and api.commits == 0

    # Channel movement is already durable; retry only the receipt-bound Store work,
    # even if another publication has since advanced the channels further.
    head[0] = recovery_head
    monkeypatch.setattr(channel_releases, "advance_stable",
                        lambda *_args: pytest.fail("Store recovery moved the desktop head"))
    monkeypatch.setattr(docker, "promote_stable",
                        lambda *_args: pytest.fail("Store recovery moved the Docker aliases"))
    assert sequencer.reconcile(
        env, run=run, read_head=lambda: head[0], read_archive=lambda _key: manifest) == []
    assert head[0] == recovery_head and events == ["feed", "aliases", "store"]
    assert api.mode == "Immediate" and api.commits == 1
    sequencer.reconcile(env, run=run, read_head=lambda: head[0], read_archive=lambda _key: manifest)
    assert api.commits == 1


@pytest.mark.parametrize("pending_is_latest", [True, False])
def test_store_reconciliation_finds_the_newest_matching_published_submission(monkeypatch, pending_is_latest):
    from scripts.releases import channel_releases, docker, sequencer, store
    from tests.scripts.test_release_store import STORE_FILE, _Api

    newest_file = "Store-HermesBundled-2026.7000.1.0-win.msixbundle"
    manifests = {
        f"releases/tag/rc.1-v{version}/release-candidates.json":
            json.dumps({"files": [{"path": filename}]}).encode()
        for version, filename in [("0.21.5", STORE_FILE), ("0.21.6", newest_file)]
    }
    tags, releases, run = _sequencer_fixture("0.21.5", "0.21.6", manifest_digest=None)
    for version, raw in zip(("0.21.5", "0.21.6"), manifests.values()):
        tags[f"v{version}"][2]["candidateManifestSha256"] = hashlib.sha256(raw).hexdigest()
    # 0.21.6's advance finished: its candidate pointer names it.
    manifests["releases/stable/release-candidates.json"] = manifests["releases/tag/rc.1-v0.21.6/release-candidates.json"]
    for row in releases:
        row.update(draft=False, published_at="2026-09-22T01:00:00Z")
    api = _Api(files=[newest_file if pending_is_latest else STORE_FILE])
    seen = []
    release_from_env = store.release_from_env

    def release_store(env, manifest):
        result = release_from_env(env, manifest, run=api)
        seen.append((store.store_bundle(manifest), result))
        return result

    monkeypatch.setattr(store, "release_from_env", release_store)
    monkeypatch.setattr(channel_releases, "advance_stable",
                        lambda *_args: pytest.fail("Store reconciliation moved the desktop head"))
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: "0.21.6")
    monkeypatch.setattr(docker, "stable_alias_digest", lambda: "sha256:" + "b" * 64)
    monkeypatch.setattr(docker, "stable_desktop_alias_behind", lambda _tag: False)
    monkeypatch.setattr(docker, "promote_stable",
                        lambda *_args: pytest.fail("Store reconciliation moved the Docker aliases"))
    env = {"GITHUB_REPOSITORY": "example/project", "MS_STORE_PRODUCT_ID": "9NTEST",
           "MS_STORE_TENANT_ID": "T", "MS_STORE_CLIENT_ID": "C", "MS_STORE_CLIENT_SECRET": "S"}
    assert sequencer.reconcile(
        env, run=run, read_head=lambda: "0.21.6", read_archive=manifests.__getitem__) == []
    # A newer public release may have failed its non-blocking Store upload;
    # only a package mismatch permits trying an older public release.
    assert seen == ([(newest_file, "immediate")] if pending_is_latest else
                    [(newest_file, "superseded"), (STORE_FILE, "immediate")])
    assert api.mode == "Immediate" and api.commits == 1


def test_store_reconciliation_stops_at_a_draft_an_abandoned_earlier_attempt_owns(monkeypatch):
    """0.21.7's rc.1 uploaded the pending draft and was abandoned; rc.2 was abandoned too, so the
    one-record-per-version view keeps only rc.2. The draft still has an unpublished owner."""
    from scripts.releases import channel_releases, docker, sequencer, store
    from tests.scripts.test_release_store import STORE_FILE, _Api

    newest_file = "Store-HermesBundled-2026.7000.1.0-win.msixbundle"
    manifests = {
        f"releases/tag/rc.1-v{version}/release-candidates.json":
            json.dumps({"files": [{"path": filename}]}).encode()
        for version, filename in [("0.21.5", STORE_FILE), ("0.21.6", newest_file)]
    }
    tags, releases, run = _sequencer_fixture("0.21.5", "0.21.6", manifest_digest=None)
    for version, raw in zip(("0.21.5", "0.21.6"), manifests.values()):
        tags[f"v{version}"][2]["candidateManifestSha256"] = hashlib.sha256(raw).hexdigest()
    for attempt, claim_object, marker_object in ((1, "c", "e"), (2, "d", "f")):
        tags[f"rc.{attempt}-v0.21.7"] = (claim_object * 40, "a" * 40, _claim_message("0.21.7", attempt, "a" * 40))
        tags[f"abandoned-rc.{attempt}-v0.21.7"] = (marker_object * 40, "a" * 40, {})
    manifests["releases/stable/release-candidates.json"] = manifests["releases/tag/rc.1-v0.21.6/release-candidates.json"]
    for row in releases:
        row.update(draft=False, published_at="2026-09-22T01:00:00Z")
    api = _Api(status="PendingCommit", files=["Store-HermesBundled-2026.7100.1.0-win.msixbundle"],
               claim_tag="rc.1-v0.21.7")
    seen = []
    release_from_env = store.release_from_env

    def release_store(env, manifest):
        seen.append(store.store_bundle(manifest))
        return release_from_env(env, manifest, run=api)

    monkeypatch.setattr(store, "release_from_env", release_store)
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: "0.21.6")
    monkeypatch.setattr(docker, "stable_alias_digest", lambda: "sha256:" + "b" * 64)
    monkeypatch.setattr(docker, "stable_desktop_alias_behind", lambda _tag: False)
    env = {"GITHUB_REPOSITORY": "example/project", "MS_STORE_PRODUCT_ID": "9NTEST",
           "MS_STORE_TENANT_ID": "T", "MS_STORE_CLIENT_ID": "C", "MS_STORE_CLIENT_SECRET": "S"}
    assert sequencer.reconcile(
        env, run=run, read_head=lambda: "0.21.6", read_archive=manifests.__getitem__) == []
    assert seen == [newest_file]
    assert api.commits == 0


def _registry(monkeypatch, images: dict[str, str]) -> dict[str, str]:
    """A fake image registry behind docker._inspect: tag -> digest, a missing tag fails like the CLI."""
    from scripts.releases import docker

    def inspect(reference, _run):
        tag = reference.removeprefix(f"{docker.IMAGE}:")
        if tag not in images:
            raise subprocess.CalledProcessError(1, ["docker", "buildx", "imagetools", "inspect", reference])
        return images[tag]

    monkeypatch.setattr(docker, "_inspect", inspect)
    return images


SLIM, DESKTOP, OLD = "sha256:" + "b" * 64, "sha256:" + "c" * 64, "sha256:" + "9" * 64


def _unfinished_head_fixture(monkeypatch, pointer, *, slim=None, desktop=None):
    """0.21.5 is public and the protected desktop head, but its advance stopped after the head moved:
    publish_release writes the candidate pointer last, then the slim and the desktop Docker aliases."""
    from hermes_cli.release_channels import ChannelError
    from scripts.releases import channel_releases, docker, store

    archived = json.dumps({"tag": "v0.21.5", "packages": []}).encode()
    tags, releases, run = _sequencer_fixture("0.21.5", manifest_digest=hashlib.sha256(archived).hexdigest(),
                                             docker_digest=SLIM)
    for row in releases:
        row.update(draft=False, published_at="2026-09-22T01:00:00Z")
    objects = {"releases/tag/rc.1-v0.21.5/release-candidates.json": archived}
    if pointer is not None:
        objects["releases/stable/release-candidates.json"] = archived if pointer == "current" else pointer

    def read_archive(key):
        if key not in objects:
            raise ChannelError(f"Release archive object is unavailable: {key}")
        return objects[key]

    images = _registry(monkeypatch, {"rc.1-v0.21.5": SLIM, "rc.1-v0.21.5-desktop": DESKTOP})
    images.update({alias: digest for alias, digest in (("stable", slim), ("stable-desktop", desktop)) if digest})
    events = []

    def advance(_env, record, _root):
        events.append(("feed", record["version"]))
        objects["releases/stable/release-candidates.json"] = archived

    def promote(claim_tag, moved, release_tag):
        events.append(("aliases", claim_tag, release_tag))
        images.update({"stable": moved, "stable-desktop": images[f"{claim_tag}-desktop"]})

    monkeypatch.setattr(channel_releases, "advance_stable", advance)
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: "0.21.5")
    monkeypatch.setattr(docker, "promote_stable", promote)
    monkeypatch.setattr(store, "release_from_env", lambda *_a: None)
    return tags, run, read_archive, events


@pytest.mark.parametrize("pointer,slim,desktop", [
    (b'{"tag":"v0.21.4"}\n', OLD, OLD),  # the pointer write failed, so the aliases never moved
    (None, OLD, OLD),                    # the first bundled release's pointer write failed
    ("current", OLD, OLD),               # the pointer landed but its read-back or the slim promotion failed
    ("current", SLIM, OLD),              # the slim aliases moved and the desktop ones failed
])
def test_a_head_whose_advance_stopped_after_the_head_moved_finishes_it(monkeypatch, pointer, slim, desktop):
    """The head already names 0.21.5, so plan() alone would call it done; its pointer (the source
    channel's update target) or its Docker aliases never moved. The pass advances it again."""
    from scripts.releases import sequencer

    _tags, run, read_archive, events = _unfinished_head_fixture(monkeypatch, pointer, slim=slim, desktop=desktop)
    env = {"GITHUB_REPOSITORY": "example/project"}

    assert sequencer.reconcile(env, run=run, read_head=lambda: "0.21.5", read_archive=read_archive) == [
        {"advance": "0.21.5"}]
    assert events == [("feed", "0.21.5"), ("aliases", "rc.1-v0.21.5", "v0.21.5")]
    assert sequencer.reconcile(env, run=run, read_head=lambda: "0.21.5", read_archive=read_archive) == []
    assert len(events) == 2


def test_an_unreadable_attempt_desktop_image_does_not_abort_the_pass(monkeypatch):
    """Pointer and slim alias are current; the recovery check of stable-desktop then needs the
    attempt's -desktop image, and a registry error there proves nothing about the promotion.
    The pass carries on (here with nothing to do) instead of failing before it can plan."""
    from scripts.releases import docker, sequencer

    _tags, run, read_archive, events = _unfinished_head_fixture(monkeypatch, "current", slim=SLIM, desktop=OLD)
    registry = docker._inspect

    def inspect(reference, run_):
        if reference == f"{docker.IMAGE}:rc.1-v0.21.5-desktop":
            raise subprocess.CalledProcessError(1, ["docker", "buildx", "imagetools", "inspect", reference])
        return registry(reference, run_)

    monkeypatch.setattr(docker, "_inspect", inspect)

    assert sequencer.reconcile({"GITHUB_REPOSITORY": "example/project"}, run=run, read_head=lambda: "0.21.5",
                               read_archive=read_archive) == []
    assert events == []


def test_an_unfinished_head_under_a_newer_release_repeats_only_its_desktop_advance(monkeypatch):
    """A newer release already moved the aliases; repeating 0.21.5's whole advance would move them back."""
    from scripts.releases import sequencer

    _tags, run, read_archive, events = _unfinished_head_fixture(monkeypatch, b'{"tag":"v0.21.4"}\n')
    env = {"GITHUB_REPOSITORY": "example/project"}

    assert sequencer.reconcile(env, run=run, read_head=lambda: "0.21.6", read_archive=read_archive) == [
        {"finish": "0.21.5"}]
    assert events == [("feed", "0.21.5")]
    assert sequencer.reconcile(env, run=run, read_head=lambda: "0.21.6", read_archive=read_archive) == []
    assert events == [("feed", "0.21.5")]


@pytest.mark.parametrize("pointer_current", [True, False])
@pytest.mark.parametrize("failed_probes", [1, 2])
def test_a_registry_error_never_rolls_the_aliases_back_to_the_desktop_head(monkeypatch, pointer_current,
                                                                          failed_probes):
    """A newer Docker-only 0.21.6 owns the aliases. The first alias probe fails, so the channel head
    falls back to the desktop head 0.21.5; the recovery probe then sees 0.21.6's digest (that
    release's, not a sign 0.21.5's promotion stopped) or fails too (owner unknown). A stale 0.21.5
    pointer still gets its desktop advance, without the Docker promotion that would move the
    aliases back."""
    from hermes_cli.release_channels import ChannelError
    from scripts.releases import channel_releases, docker, sequencer, store

    archived = json.dumps({"tag": "v0.21.5", "packages": []}).encode()
    tags, releases, run = _sequencer_fixture(
        "0.21.5", "0.21.6", manifest_digest=hashlib.sha256(archived).hexdigest(), docker_digest=SLIM)
    newer = "sha256:" + "e" * 64
    claim = tags["rc.1-v0.21.6"][2]
    claim.pop("skipBundles"), claim.pop("skipTests")
    claim["lanes"] = ["docker"]
    tags["v0.21.6"][2].update(dockerManifestDigest=newer, candidateManifestSha256=None)  # builds no bundle
    for row in releases:
        row.update(draft=False, published_at="2026-09-22T01:00:00Z")
    objects = {"releases/tag/rc.1-v0.21.5/release-candidates.json": archived}
    if pointer_current:
        objects["releases/stable/release-candidates.json"] = archived

    def read_archive(key):
        if key not in objects:
            raise ChannelError(f"Release archive object is unavailable: {key}")
        return objects[key]

    _registry(monkeypatch, {"rc.1-v0.21.5": SLIM, "rc.1-v0.21.5-desktop": DESKTOP, "rc.1-v0.21.6": newer,
                            "stable-desktop": "sha256:" + "f" * 64})
    probes = []

    def inspect(reference, run_):
        if reference.endswith(":stable"):
            probes.append(reference)
            if len(probes) <= failed_probes:
                raise subprocess.CalledProcessError(1, ["docker"])
            return newer
        return registry_inspect(reference, run_)

    registry_inspect = docker._inspect
    monkeypatch.setattr(docker, "_inspect", inspect)
    events = []

    def advance(_env, record, _root):
        events.append(("feed", record["version"]))
        objects["releases/stable/release-candidates.json"] = archived

    monkeypatch.setattr(channel_releases, "advance_stable", advance)
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: "0.21.5")
    monkeypatch.setattr(docker, "promote_stable",
                        lambda claim_tag, _digest, _release_tag: events.append(("aliases", claim_tag)))
    monkeypatch.setattr(store, "release_from_env", lambda *_a: None)

    steps = sequencer.reconcile({"GITHUB_REPOSITORY": "example/project"}, run=run, read_archive=read_archive)

    assert steps == ([] if pointer_current else [{"finish": "0.21.5"}]) + [{"advance": "0.21.6"}]
    assert events == ([] if pointer_current else [("feed", "0.21.5")]) + [("aliases", "rc.1-v0.21.6")]
    assert len(probes) > failed_probes


def test_a_publish_that_died_before_the_retarget_is_repaired():
    from scripts.releases.sequencer import reconcile

    manifest_digest = hashlib.sha256(b"m").hexdigest()
    tags, releases, run = _sequencer_fixture(
        "0.21.5", manifest_digest=manifest_digest, drafts_on_claim_tag=True)
    # The attempt was published past a waived test: the repair keeps the notice.
    tags["waived-rc.1-v0.21.5-1"] = ("9" * 40, "a" * 40, {
        "schema": 1, "version": "0.21.5", "attempt": 1, "attemptRef": "rc.1-v0.21.5", "runId": 7,
        "runAttempt": 1, "jobs": {"nix": ["nix / nix flake check"]}, "reason": "cache blip", "waivedBy": "maint"})
    events = []
    head = ["0.21.4"]

    def advance(record):
        events.append(("advance", record["tag"]))
        head[0] = record["version"]

    steps = reconcile(
        {"GITHUB_REPOSITORY": "example/project"},
        run=run, read_head=lambda: head[0], advance_head=advance,
        read_archive=lambda _key: b"m",
    )

    # The final tag existed and the draft was still on the attempt ref: the
    # retarget and the publication rerun, then the head advances.
    assert steps == [{"advance": "0.21.5"}]
    assert events == [("advance", "v0.21.5")]
    assert releases[0]["tag_name"] == "v0.21.5" and releases[0]["draft"] is False
    assert releases[0]["body"].startswith("> [!NOTE]\n> Published with waived test: `nix / nix flake check` (cache blip")


def test_a_release_that_skipped_bundles_ships_only_its_tag_release_and_docker_aliases(monkeypatch):
    """Its receipt binds no manifest; the R2 head and Store stay put; one pass finishes it."""
    from scripts.releases import channel_releases, docker, sequencer, store

    docker_digest = "sha256:" + "b" * 64
    _tags, releases, run = _sequencer_fixture(
        "0.21.5", manifest_digest=None, docker_digest=docker_digest, skip_bundles=True)
    alias = [None]
    events = []

    def promote(claim_tag, digest, release_tag):
        events.append(("aliases", claim_tag, release_tag))
        alias[0] = digest

    monkeypatch.setattr(channel_releases, "advance_stable",
                        lambda *_args: pytest.fail("the protected R2 head moved"))
    monkeypatch.setattr(store, "release_from_env", lambda *_a: pytest.fail("the Store was released"))
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: "0.21.4")
    monkeypatch.setattr(docker, "promote_stable", promote)
    monkeypatch.setattr(docker, "stable_alias_digest", lambda: alias[0])
    env = {"GITHUB_REPOSITORY": "example/project", "REQUESTED_VERSION": "0.21.5"}

    def no_archive(_key):
        pytest.fail("a release that skipped bundles has no archive to read")

    steps = sequencer.reconcile(env, run=run, read_archive=no_archive)

    assert steps == [{"flip": "0.21.5"}, {"advance": "0.21.5"}]
    assert events == [("aliases", "rc.1-v0.21.5", "v0.21.5")]
    assert releases[0]["tag_name"] == "v0.21.5" and releases[0]["draft"] is False
    # The R2 head still names 0.21.4, but the stable alias carries the 0.21.5
    # receipt digest, so the next pass has nothing left to advance.
    assert sequencer.reconcile(env, run=run, read_archive=no_archive) == []
    assert events == [("aliases", "rc.1-v0.21.5", "v0.21.5")]


@pytest.mark.parametrize("lanes,docker,store_checked", [
    # --only windows,docker: a partial desktop set. Only the aliases move; the channel stays.
    (["windows", "docker"], True, True),
    # --only windows: no channel moves at all, so the release is finished once public.
    (["windows"], False, True),
    # --only macos-arm64,docker: no Store, no channel.
    (["macos-arm64", "docker"], True, False),
])
def test_a_partial_desktop_release_moves_only_what_it_built(monkeypatch, lanes, docker, store_checked):
    from scripts.releases import channel_releases, docker as docker_module, sequencer, store

    docker_digest = "sha256:" + "b" * 64 if docker else None
    archived = json.dumps({"files": [{"path": "Store-Product-win.msixbundle"}]}).encode()
    manifest = hashlib.sha256(archived).hexdigest()
    _tags, releases, run = _sequencer_fixture(
        "0.21.5", manifest_digest=manifest, docker_digest=docker_digest, lanes=lanes)
    alias = [None]
    events = []

    def promote(claim_tag, digest, release_tag):
        events.append(("aliases", claim_tag, release_tag))
        alias[0] = digest

    monkeypatch.setattr(channel_releases, "advance_stable",
                        lambda *_args: pytest.fail("a partial desktop set moved the protected head"))
    monkeypatch.setattr(store, "release_from_env", lambda *_a: events.append(("store",)))
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: "0.21.4")
    monkeypatch.setattr(docker_module, "promote_stable", promote)
    monkeypatch.setattr(docker_module, "stable_alias_digest", lambda: alias[0])
    env = {"GITHUB_REPOSITORY": "example/project", "REQUESTED_VERSION": "0.21.5"}

    steps = sequencer.reconcile(env, run=run, read_archive=lambda _key: archived)

    assert steps == [{"flip": "0.21.5"}, {"advance": "0.21.5"}]
    assert events == ([("aliases", "rc.1-v0.21.5", "v0.21.5")] if docker else []) + \
        ([("store",)] if store_checked else [])
    assert releases[0]["tag_name"] == "v0.21.5" and releases[0]["draft"] is False
    # Finished: the alias carries the receipt's digest, or the release moves no channel at all.
    assert sequencer.reconcile(env, run=run, read_archive=lambda _key: archived) == []


def test_the_sequencer_narrates_every_phase_on_stderr_and_keeps_stdout_json(capsys):
    """Discovery, each claim's state and why, the plan, every step and every command."""
    from scripts.releases.sequencer import reconcile

    manifest_digest = hashlib.sha256(b"m").hexdigest()
    _tags, _releases, run = _sequencer_fixture(
        "0.21.5", manifest_digest=manifest_digest, final_tags=False)
    head = ["0.21.4"]

    def advance(record):
        head[0] = record["version"]

    reconcile({"GITHUB_REPOSITORY": "example/project", "REQUESTED_VERSION": "0.21.5"},
              run=run, read_head=lambda: head[0], advance_head=advance,
              read_archive=lambda _key: b"m")
    captured = capsys.readouterr()
    assert captured.out == ""
    err = captured.err
    for expected in (
        "Stable sequencer: repository=example/project requested=0.21.5",
        "::group::Discover stable claims",
        "rc.1-v0.21.5 @ aaaaaaaaaa: GREEN — run 101 attempt 1 completed/success; draft on rc.1-v0.21.5",
        "Channel head: 0.21.4",
        "plan 0.21.5: green — publish then advance (requested)",
        "Steps: flip 0.21.5, advance 0.21.5",
        "[1/2] Publish 0.21.5",
        f"Receipt v0.21.5: manifest {manifest_digest}",
        "::notice title=Stable sequencer::v0.21.5 is public",
        "[2/2] Advance channels to 0.21.5",
        "Channel head after the pass: 0.21.5 (planned 0.21.5)",
        "Stable sequencer finished: flip 0.21.5, advance 0.21.5",
        "  $ git push origin refs/tags/v0.21.5",
    ):
        assert expected in err, expected
    assert err.count("::group::") == err.count("::endgroup::")


def test_a_held_claim_says_why_it_was_held(capsys):
    from scripts.releases.sequencer import plan

    plan([{"version": "0.21.5", "state": "green", "autopublish": False}], head="0.21.4")
    assert "plan 0.21.5: green but held" in capsys.readouterr().err


def test_main_prints_only_the_steps_on_stdout_and_annotates_a_failure(monkeypatch, capsys):
    from scripts.releases import sequencer

    monkeypatch.setattr(sequencer, "reconcile", lambda env: [{"advance": "0.21.5"}])
    sequencer.main([], {})
    assert json.loads(capsys.readouterr().out) == [{"advance": "0.21.5"}]

    def boom(env):
        raise ValueError("Stable protected head did not reach the planned version")

    monkeypatch.setattr(sequencer, "reconcile", boom)
    with pytest.raises(ValueError):
        sequencer.main([], {})
    captured = capsys.readouterr()
    assert captured.out == ""
    assert ("::error title=Stable sequencer failed::ValueError: "
            "Stable protected head did not reach the planned version") in captured.err


def test_reconcile_promotes_linux_stable_feeds_only_after_actual_publication(tmp_path, r2_server, monkeypatch, capsys):  # health: allow F811 -- pytest injects the imported r2_server fixture by parameter name
    from scripts.releases import channel_releases, docker, lanes as lane_set, linux, sequencer, store
    from tests.scripts.test_release_linux import _stage_both_arches_via_handoff

    version = "0.23.6"
    tag = f"v{version}"
    archive = f"rc.1-{tag}"
    commit = "a" * 40
    manifest_bytes = json.dumps({"tag": tag, "packages": []}).encode()
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()

    _tags, _releases, run = _sequencer_fixture(
        version,
        manifest_digest=manifest_digest,
        final_tags=False,
        lanes=lane_set.select(with_=["linux"]),
    )
    # Stage Linux handoffs and cross-run smoke evidence under rc.1-v0.23.6 (for commit 'a'*40).
    monkeypatch.setattr("tests.scripts.test_release_linux.COMMIT", commit)
    _stage_both_arches_via_handoff(tmp_path, tag, archive=archive)
    rec = linux.record_evidence_from_env({
        "RELEASE_TAG": tag, "RELEASE_ARCHIVE_TAG": archive, "RELEASE_COMMIT": commit,
        "LINUX_X64_STAGED": "true", "LINUX_X64_SMOKE_PASSED": "true",
        "LINUX_ARM64_STAGED": "true", "LINUX_ARM64_SMOKE_PASSED": "true",
    })
    assert rec["recorded"] is True

    head = ["0.23.5"]
    monkeypatch.setattr(channel_releases, "advance_stable", lambda _env, record, _dir: head.__setitem__(0, record["version"]))
    monkeypatch.setattr(channel_releases, "stable_head_version", lambda _env: head[0])
    monkeypatch.setattr(docker, "promote_stable", lambda *_args: None)
    monkeypatch.setattr(docker, "stable_alias_digest", lambda: "sha256:" + "b" * 64)
    monkeypatch.setattr(docker, "stable_desktop_alias_behind", lambda _tag: False)
    monkeypatch.setattr(store, "release_from_env", lambda *_args: "noop")

    # 1. Held green rehearsal (no-op sequencer pass): ZERO stable Linux feed writes.
    r2_server.requests.clear()
    env = {"GITHUB_REPOSITORY": "example/project"}
    assert sequencer.reconcile(env, run=run, read_head=lambda: head[0], read_archive=lambda _k: manifest_bytes) == []
    assert "releases/linux/stable/stable-linux.yml" not in r2_server.store
    assert r2_server.requests == []

    # 2. Explicit promotion of v0.23.6: publishes both releases/linux/stable/ feeds.
    env_promote = {"GITHUB_REPOSITORY": "example/project", "REQUESTED_VERSION": version}
    steps = sequencer.reconcile(env_promote, run=run, read_head=lambda: head[0], read_archive=lambda _k: manifest_bytes)
    assert steps == [{"flip": version}, {"advance": version}]
    assert "releases/linux/stable/stable-linux.yml" in r2_server.store
    assert "releases/linux/stable/stable-linux-arm64.yml" in r2_server.store

    # 3. Diagnostic failure in Linux reconciliation warns without failing or rolling back sequencer.
    monkeypatch.setattr(linux, "publish_stable_record", lambda _rec: (_ for _ in ()).throw(ValueError("simulated R2 outage")))
    capsys.readouterr()
    assert sequencer.reconcile(env, run=run, read_head=lambda: head[0], read_archive=lambda _k: manifest_bytes) == []
    assert "::warning title=Linux AppImage feeds::ValueError: simulated R2 outage" in capsys.readouterr().err


def _linux_record(archive="rc.1-v0.23.6"):
    return {"state": "published", "lanes": frozenset({"linux"}), "version": "0.23.6",
            "tag": "v0.23.6", "claim_tag": archive, "commit": "a" * 40}


def test_reconcile_linux_warns_when_a_truncated_r2_read_outlasts_the_retries(r2_server, monkeypatch, capsys):  # health: allow F811 -- pytest injects the imported r2_server fixture by parameter name
    from scripts.releases import linux, r2, sequencer
    from tests.scripts.test_release_r2 import _R2StubHandler

    record = _linux_record()
    key = linux.evidence_key(record["claim_tag"])
    r2_server.store[key] = (b'{"schema":1}\n', '"receipt"')
    send = _R2StubHandler._send

    def truncated(handler, status, body, headers=None):
        if handler._key() != key:
            return send(handler, status, body, headers)
        handler.send_response(status)
        handler.send_header("Content-Length", str(len(body) + 64))
        handler.end_headers()
        handler.wfile.write(body)

    monkeypatch.setattr(_R2StubHandler, "_send", truncated)
    monkeypatch.setattr(r2.time, "sleep", lambda _: None)

    sequencer._reconcile_linux([record])

    assert [path for method, path, _ in r2_server.requests if method == "GET"] == [f"/hermes-releases/{key}"] * 3
    assert "::warning title=Linux AppImage feeds::" in capsys.readouterr().err


def test_reconcile_linux_warns_when_the_smoke_receipt_is_missing(r2_server, capsys):  # health: allow F811 -- pytest injects the imported r2_server fixture by parameter name
    from scripts.releases import linux, sequencer

    record = _linux_record()
    sequencer._reconcile_linux([record])

    captured = capsys.readouterr()
    assert captured.out == ""
    assert (f"::warning title=Linux AppImage feeds::missing staged Linux smoke evidence receipt at "
            f"{linux.evidence_key(record['claim_tag'])}") in captured.err
    assert [method for method, _path, _ in r2_server.requests] == ["GET"]


def test_reconcile_linux_warns_when_the_live_feed_is_not_yaml(tmp_path, r2_server, capsys):  # health: allow F811 -- pytest injects the imported r2_server fixture by parameter name
    from scripts.releases import linux, sequencer
    from tests.scripts.test_release_linux import COMMIT, _stage_both_arches_via_handoff

    record = {**_linux_record(), "commit": COMMIT}
    _stage_both_arches_via_handoff(tmp_path, record["tag"], archive=record["claim_tag"])
    evidence = {arch: linux.ArchEvidence(arch=arch, claim_tag=record["claim_tag"], commit=COMMIT,
                                         staged=True, smoke_passed=True) for arch in linux.ARCHES}
    assert linux.record_evidence(tag=record["tag"], commit=COMMIT, arch_evidence=evidence,
                                 archive=record["claim_tag"])["recorded"] is True
    live = linux.linux_feed_spec("stable", "x64")["key"]
    r2_server.store[live] = (b"version: [0.23.5\n", '"live"')
    r2_server.requests.clear()
    capsys.readouterr()

    sequencer._reconcile_linux([record])

    assert "::warning title=Linux AppImage feeds::" in capsys.readouterr().err
    assert r2_server.store[live] == (b"version: [0.23.5\n", '"live"')
    assert [path for method, path, _ in r2_server.requests if method == "PUT"] == []


def test_reconcilers_bound_r2_time_and_warn_on_stalled_endpoint(monkeypatch, capsys):
    import time
    from scripts.releases import channel_releases, r2, sequencer
    from tests.scripts.test_release_r2 import _stalling_tcp_server

    port, _accepted, close = _stalling_tcp_server()
    monkeypatch.setenv("CLOUDFLARE_R2_ACCOUNT_ID", "loopback")
    monkeypatch.setenv("CLOUDFLARE_R2_ACCESS_KEY_ID", "test-inert")
    monkeypatch.setenv("CLOUDFLARE_R2_SECRET_ACCESS_KEY", "test-inert")
    monkeypatch.setenv("CLOUDFLARE_R2_BUCKET", "hermes-releases")
    monkeypatch.setattr(r2, "s3_endpoint", lambda _acct: f"http://127.0.0.1:{port}")
    monkeypatch.setattr(sequencer, "RECONCILE_R2_BUDGET_SECONDS", 0.25)
    monkeypatch.setattr(sequencer, "RECONCILE_R2_REQUEST_TIMEOUT", 0.08)

    try:
        # 1. Stalled Linux receipt GET warns cleanly inside the budget instead of stalling 600s x 3.
        start = time.monotonic()
        sequencer._reconcile_linux([_linux_record()])
        assert time.monotonic() - start < 5.0
        err = capsys.readouterr().err
        assert "::warning title=Linux AppImage feeds::TimeoutError:" in err

        # 2. Stalled Store archive manifest GET warns cleanly inside the same budget.
        store_record = {
            **_linux_record(),
            "lanes": frozenset({"windows-store"}),
            "candidate_manifest_sha256": "0" * 64,
        }
        start = time.monotonic()
        sequencer._reconcile_store({}, [store_record], channel_releases.read_archive_bytes)
        assert time.monotonic() - start < 5.0
        err = capsys.readouterr().err
        assert "::warning title=Microsoft Store::" in err

        # 3. Non-timeout R2RequestError during Store archive read also warns instead of crashing.
        def _fail_r2(key: str) -> bytes:
            raise r2.R2RequestError("GET", f"/{key}", 502, "bad gateway")

        sequencer._reconcile_store({}, [store_record], _fail_r2)
        err = capsys.readouterr().err
        assert "::warning title=Microsoft Store::R2 GET /" in err and "-> 502: bad gateway." in err
    finally:
        close()


def _published_store_records(versions_and_files):
    manifests = {}
    records = []
    for version, filename in versions_and_files:
        claim_tag = f"rc.1-v{version}"
        raw = json.dumps({"files": [{"path": filename}]}).encode()
        manifests[f"releases/tag/{claim_tag}/release-candidates.json"] = raw
        records.append({
            "state": "published",
            "lanes": frozenset({"windows-store"}),
            "version": version,
            "tag": f"v{version}",
            "claim_tag": claim_tag,
            "candidate_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        })
    return records, manifests


def test_reconcile_store_reuses_token_and_pending_submission_across_published_fallback(monkeypatch):
    from scripts.releases import sequencer, store
    from tests.scripts.test_release_store import STORE_FILE, _Api

    records, manifests = _published_store_records([
        ("0.21.5", STORE_FILE),
        ("0.21.6", "Store-HermesBundled-2026.7000.1.0-win.msixbundle"),
        ("0.21.7", "Store-HermesBundled-2026.7001.1.0-win.msixbundle"),
    ])
    api = _Api(status="PendingCommit", files=[STORE_FILE])
    release_from_env = store.release_from_env
    monkeypatch.setattr(store, "release_from_env", lambda env, manifest: release_from_env(env, manifest, run=api))
    env = {"MS_STORE_PRODUCT_ID": "9NTEST", "MS_STORE_TENANT_ID": "T",
           "MS_STORE_CLIENT_ID": "C", "MS_STORE_CLIENT_SECRET": "S"}

    sequencer._reconcile_store(env, records, manifests.__getitem__)

    assert api.mode == "Immediate" and api.commits == 1
    assert sum(1 for r in api.requests if r["url"].endswith("/token")) == 1
    assert sum(1 for r in api.requests if r["method"] == "GET" and r["url"].endswith("/applications/9NTEST")) == 1
    assert sum(1 for r in api.requests if r["method"] == "GET" and r["url"].endswith(f"/submissions/{api.pending}")) == 1


def test_reconcile_store_stops_when_pending_draft_belongs_to_an_unpublished_claim(monkeypatch, capsys):
    from scripts.releases import sequencer, store
    from tests.scripts.test_release_store import STORE_FILE, _Api

    records, manifests = _published_store_records([
        ("0.21.4", "Store-HermesBundled-2026.6800.1.0-win.msixbundle"),
        ("0.21.5", STORE_FILE),
        ("0.21.6", "Store-HermesBundled-2026.7000.1.0-win.msixbundle"),
    ])
    records.append({
        "state": "running",
        "lanes": frozenset({"windows-store"}),
        "version": "0.21.7",
        "tag": "v0.21.7",
        "claim_tag": "rc.1-v0.21.7",
        "candidate_manifest_sha256": None,
    })
    api = _Api(
        status="PendingCommit",
        files=["Store-HermesBundled-2026.7100.1.0-win.msixbundle"],
        claim_tag="rc.1-v0.21.7",
    )
    release_from_env = store.release_from_env
    monkeypatch.setattr(store, "release_from_env", lambda env, manifest: release_from_env(env, manifest, run=api))
    read_keys = []

    def read_archive(key):
        read_keys.append(key)
        return manifests[key]

    env = {"MS_STORE_PRODUCT_ID": "9NTEST", "MS_STORE_TENANT_ID": "T",
           "MS_STORE_CLIENT_ID": "C", "MS_STORE_CLIENT_SECRET": "S"}

    sequencer._reconcile_store(env, records, read_archive)

    assert api.commits == 0
    assert read_keys == ["releases/tag/rc.1-v0.21.6/release-candidates.json"]
    assert sum(1 for r in api.requests if r["url"].endswith("/token")) == 1
    assert sum(1 for r in api.requests if r["method"] == "GET" and r["url"].endswith("/applications/9NTEST")) == 1
    assert capsys.readouterr().out.count("::warning title=Microsoft Store::") == 1


def test_reconcile_store_walks_older_published_when_pending_claim_is_also_published(monkeypatch):
    from scripts.releases import sequencer, store
    from tests.scripts.test_release_store import STORE_FILE, _Api

    records, manifests = _published_store_records([
        ("0.21.5", STORE_FILE),
        ("0.21.6", "Store-HermesBundled-2026.7000.1.0-win.msixbundle"),
    ])
    api = _Api(status="PendingCommit", files=[STORE_FILE], claim_tag="rc.1-v0.21.5")
    release_from_env = store.release_from_env
    monkeypatch.setattr(store, "release_from_env", lambda env, manifest: release_from_env(env, manifest, run=api))
    env = {"MS_STORE_PRODUCT_ID": "9NTEST", "MS_STORE_TENANT_ID": "T",
           "MS_STORE_CLIENT_ID": "C", "MS_STORE_CLIENT_SECRET": "S"}

    sequencer._reconcile_store(env, records, manifests.__getitem__)

    assert api.mode == "Immediate" and api.commits == 1
    assert sum(1 for r in api.requests if r["url"].endswith("/token")) == 1
    assert sum(1 for r in api.requests if r["method"] == "GET" and r["url"].endswith("/applications/9NTEST")) == 1


def _failed_job(name, *, job_id=100, conclusion="failure", step_name="Run checks", steps=None):
    if steps is None:
        steps = [
            {"name": "Set up job", "status": "completed", "conclusion": "success",
             "started_at": "2026-10-21T10:00:00Z", "completed_at": "2026-10-21T10:00:05Z"},
            {"name": step_name, "status": "completed", "conclusion": "failure",
             "started_at": "2026-10-21T10:01:00Z", "completed_at": "2026-10-21T10:05:00Z"},
            {"name": "Complete job", "status": "completed", "conclusion": "success",
             "started_at": "2026-10-21T10:05:01Z", "completed_at": "2026-10-21T10:05:03Z"},
        ]
    return {"id": job_id, "name": name, "status": "completed", "conclusion": conclusion, "steps": steps}


def _summary_gates_failed():
    return [
        _failed_job("All release acceptance checks pass", job_id=9901, step_name="Run gate"),
        _failed_job("All artifact publication succeeded", job_id=9902, step_name="Run gate"),
        _failed_job("Stable release is green", job_id=9903, step_name="Run gate"),
    ]


def test_flaky_retry_table_only_names_real_e2e_jobs_and_excludes_deterministic_checks():
    from scripts.releases import retry_policy, workflow_jobs

    reachable = workflow_jobs.reachable_jobs()
    assert retry_policy.FLAKY_RETRY_JOBS <= reachable
    deterministic_samples = {
        ("js-tests.yml", "check"),
        ("lint.yml", "lint"),
        ("repo-guards.yml", "guards"),
        ("tests.yml", "test"),
        ("tests.yml", "e2e-upgrade-plan"),
        ("tests-os.yml", "os-tests"),
        ("tests-os.yml", "os-tests-win-arm64"),
        ("rust-tests.yml", "bootstrap-installer"),
        ("catalog-tests.yml", "catalog-tests"),
        ("docs-site-checks.yml", "docs-site-checks"),
        ("remote-backends.yml", "real-backends"),
        ("bootstrap-installer.yml", "posix"),
        ("bootstrap-installer.yml", "windows"),
        ("nix.yml", "flake-check"),
        ("nix.yml", "pnpm-deps-hash"),
        ("pm-bundle.yml", "bundle"),
        ("termux-verify.yml", "contracts"),
        ("docker.yml", "build"),
        ("desktop-bundled-release.yml", "build-win32-x64-release"),
        ("desktop-release-win32-bundle.yml", "assemble-win32-bundle"),
        ("desktop-release-publish.yml", "stable-publish"),
        ("install-e2e.yml", "generate-matrix"),
        ("stable-release.yml", "bootstrap-version"),
        ("stable-release.yml", "admit"),
        ("ci.yaml", "detect"),
    }
    assert retry_policy.FLAKY_RETRY_JOBS.isdisjoint(deterministic_samples)


def test_deterministic_ci_failure_burns_immediately_without_calling_rerun(capsys):
    """Regression for rc.2-v1.0.1: a Vitest TypeError in JS & TS checks (2/2) burns on attempt 1
    instead of wasting attempts 2 and 3, even when an earlier succeeded setup step or a passing
    check group in the same step mentioned transient network strings."""
    from scripts.releases.sequencer import reconcile

    commit = "c" * 40
    tags = {"rc.2-v1.0.1": ("2" * 40, commit, _claim_message("1.0.1", 2, commit))}
    failed_run = {
        "id": 48634454811, "status": "completed", "conclusion": "failure", "run_attempt": 1,
        "display_title": "Stable release rc.2-v1.0.1", "head_branch": "main", "head_sha": "0" * 40,
    }
    js_job_name = "Full CI pipeline / JS & TS checks / JS & TS checks (2/2)"
    run_jobs = {
        48634454811: [
            _failed_job(
                js_job_name,
                job_id=501,
                steps=[
                    {"name": "Set up job", "status": "completed", "conclusion": "success",
                     "started_at": "2026-10-21T10:00:00Z", "completed_at": "2026-10-21T10:00:05Z"},
                    {"name": "Restore node_modules", "status": "completed", "conclusion": "success",
                     "started_at": "2026-10-21T10:00:06Z", "completed_at": "2026-10-21T10:00:30Z"},
                    {"name": "Run all workspace checks", "status": "completed", "conclusion": "failure",
                     "started_at": "2026-10-21T10:01:00Z", "completed_at": "2026-10-21T10:06:00Z"},
                ],
            ),
            _failed_job("Full CI pipeline / All required checks pass (v2)", job_id=502),
            *_summary_gates_failed(),
        ]
    }
    vitest_log = "\n".join([
        "\ufeff2026-10-21T10:00:15.1234567Z Warning: 502 Bad Gateway while restoring cache",
        "2026-10-21T10:01:30.0000000Z ##[group]PASS tests-js :: check (12.0s)",
        "2026-10-21T10:01:31.0000000Z stderr | transient-failures.test.mjs: simulated ECONNRESET 502 Bad Gateway",
        "2026-10-21T10:01:32.0000000Z ##[endgroup]",
        "2026-10-21T10:02:10.0000000Z ##[group]FAIL apps/desktop :: check:test:desktop:all (42.1s)",
        "2026-10-21T10:02:11.0000000Z FAIL electron/preview-file-scope.test.ts",
        "2026-10-21T10:02:11.1000000Z TypeError: Cannot read properties of undefined (reading 'scope')",
        "2026-10-21T10:02:12.0000000Z ##[endgroup]",
        "2026-10-21T10:05:59.0000000Z ::error::1 of 6 checks failed",
    ])
    discover_run = _discover_run(tags, workflow_runs=[failed_run], run_jobs=run_jobs, job_logs={501: vitest_log})
    posted = []

    def run(argv):
        if argv[:4] == ["gh", "api", "--method", "POST"]:
            posted.append(argv[-1])
            return ""
        return discover_run(argv)

    steps = reconcile({"GITHUB_REPOSITORY": "example/project"}, run=run,
                      read_head=lambda: None, advance_head=lambda _record: None)
    assert posted == []
    assert steps == []
    err = capsys.readouterr().err
    assert "rc.2-v1.0.1 @ cccccccccc: BURNED — run 48634454811 attempt 1 completed/failure" in err
    assert "burned without retry" in err
    assert js_job_name in err
    notice_line = (f"::notice title=Stable sequencer::rc.2-v1.0.1 burned without retry: "
                   f"deterministic failure in {js_job_name}")
    assert err.count(notice_line) == 1


@pytest.mark.parametrize("job_name,aggregator", [
    ("Full CI pipeline / JS & TS checks / JS & TS checks (2/2)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python lints / Python lints", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Repository guards / Repository guards", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python tests / Run tests (3/6)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / macOS-only tests", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / Windows-only tests (arm64)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Rust tests / cargo test (bootstrap installer)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Catalog tests / Catalog tests", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Docs Site / docs-site-checks", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python tests / e2e-upgrade-plan", "Full CI pipeline / All required checks pass (v2)"),
    ("Install and update E2E / Expand combinations", "Install and update E2E / Source matrix gate"),
    ("Build signed release candidates (win32-x64) / bundled win32-x64",
     "Build signed release candidates (win32-x64) / Stable bundle phase completed"),
    ("Docker build and tests / Build and test image (slim/amd64)",
     "Docker build and tests / Docker phase requirements met"),
    ("nix / nix flake check", None),
    ("pm-bundle / bundle linux-x64", None),
    ("Bootstrap installer release identity", None),
    ("Unrecognized custom check job", None),
])
def test_deterministic_checks_and_builds_burn_immediately_without_transient_evidence(job_name, aggregator):
    from scripts.releases import retry_policy

    jobs = [_failed_job(job_name, job_id=10), *_summary_gates_failed()]
    if aggregator is not None:
        jobs.append(_failed_job(aggregator, job_id=11))
    decision = retry_policy.classify_attempt(
        jobs,
        run_conclusion="failure",
        read_log=lambda _job_id: "AssertionError: deterministic regression\n",
    )
    assert not decision.retryable
    assert [item.name for item in decision.non_retryable] == [job_name]
    assert decision.non_retryable[0].kind is retry_policy.FailureKind.DETERMINISTIC
    assert job_name in decision.reason


@pytest.mark.parametrize("job_name,extra_aggregator", [
    ("Full CI pipeline / Python tests / e2e", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Python tests / e2e-upgrade (core)", "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / Windows E2E (real processes)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / OS-specific tests / Windows install + update E2E / "
     "Windows install.ps1 + hermes update E2E (01-install)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Desktop core E2E / Desktop core E2E (Linux, 2/4)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("Full CI pipeline / Desktop update E2E / Desktop install/update E2E (Linux, source)",
     "Full CI pipeline / All required checks pass (v2)"),
    ("windows-live / venv-holder live E2E (windows-latest)", None),
    ("Install and update E2E / linux: installer-script -> hermes-update (v1.0.0 -> HEAD) / install & update",
     "Install and update E2E / Source matrix gate"),
    ("Install and update E2E / windows: installer-script -> hermes-update (v1.0.0 -> HEAD) / e2e",
     "Install and update E2E / Source matrix gate"),
    ("Install and update E2E / macos: dmg -> open-app-update (v1.0.0 -> HEAD) / Hermes-Setup.dmg",
     "Install and update E2E / Source matrix gate"),
    ("Windows signed-package acceptance (x64, https://hermes-assets.nousresearch.com/releases/tag/rc.2-... / "
     "Windows packaged bundle (open-app-update)", None),
    ("macOS arm64 signed-package acceptance (arm64, https://hermes-assets.nousresearch.com/releases/tag/rc.2-... / "
     "macOS packaged bundle (open-app-update)", None),
    ("Smoke Windows arm64 MSIX / Windows install and chat", "Stage verified stable candidate artifacts"),
    ("Smoke macOS arm64 dmg/zip (dmg) / macOS install and chat", "Stage verified stable candidate artifacts"),
])
def test_flaky_e2e_and_smoke_jobs_retry_without_reading_logs(job_name, extra_aggregator):
    from scripts.releases import retry_policy

    jobs = [_failed_job(job_name, job_id=20), *_summary_gates_failed()]
    if extra_aggregator is not None:
        jobs.append(_failed_job(extra_aggregator, job_id=21))

    def forbid_log(_job_id):
        raise AssertionError("flaky E2E jobs do not need a log fetch")

    decision = retry_policy.classify_attempt(jobs, run_conclusion="failure", read_log=forbid_log)
    assert decision.retryable
    assert len(decision.failures) == 1
    assert decision.failures[0].name == job_name
    assert decision.failures[0].kind is retry_policy.FailureKind.FLAKY_E2E


def test_infra_and_transient_faults_make_deterministic_jobs_retryable(capsys):
    from scripts.releases import retry_policy

    js_name = "Full CI pipeline / JS & TS checks / JS & TS checks (2/2)"
    no_log = lambda _job_id: (_ for _ in ()).throw(AssertionError("unexpected log read"))

    # 1. Job timed_out or cancelled -> retryable without reading logs.
    for conclusion in ("timed_out", "cancelled"):
        decision = retry_policy.classify_attempt(
            [_failed_job(js_name, conclusion=conclusion), *_summary_gates_failed()],
            read_log=no_log,
        )
        assert decision.retryable and decision.failures[0].kind is retry_policy.FailureKind.INFRA_TIMEOUT

    # 2. Runner crash: empty steps, no failed step, or only runner lifecycle step failed.
    for steps in (
        [],
        [{"name": "Set up job", "conclusion": "success"}, {"name": "Run all workspace checks", "conclusion": None}],
        [{"name": "Set up job", "conclusion": "failure"}],
    ):
        decision = retry_policy.classify_attempt(
            [_failed_job(js_name, steps=steps), *_summary_gates_failed()],
            read_log=no_log,
        )
        assert decision.retryable and decision.failures[0].kind is retry_policy.FailureKind.INFRA_RUNNER

    # 3. Transient network/service fault or runner shutdown in failed step's log -> retryable.
    for sample in (
        "ERR_PNPM_META_FETCH_FAIL GET https://registry.npmjs.org/foo: 502 Bad Gateway",
        "fatal: RPC failed; curl 56 Recv failure: Connection reset by peer",
        "##[error]The runner has received a shutdown signal.",
    ):
        decision = retry_policy.classify_attempt(
            [_failed_job(js_name, job_id=77), *_summary_gates_failed()],
            read_log=lambda _id, text=sample: f"2026-10-21T10:02:00.0000000Z {text}\n",
        )
        assert decision.retryable and decision.failures[0].kind is retry_policy.FailureKind.TRANSIENT_LOG, sample

    # 4. A line announcing a retry does not turn a deterministic failure into a transient one.
    decision = retry_policy.classify_attempt(
        [_failed_job(js_name, job_id=78), *_summary_gates_failed()],
        read_log=lambda _id: (
            "2026-10-21T10:02:00.0000000Z Warning: 502 Bad Gateway, retrying in 5s\n"
            "2026-10-21T10:03:00.0000000Z TypeError: broken assertion\n"
        ),
    )
    assert not decision.retryable

    # 5. Unavailable log warns and fails closed to deterministic instead of crashing.
    def fail_log(_argv):
        raise subprocess.CalledProcessError(1, ["gh", "api"])

    assert retry_policy.read_job_log("example/project", 79, fail_log, sleep=lambda _: None) is None
    assert "::warning::could not read log for job 79" in capsys.readouterr().err


def test_failed_step_that_logged_nothing_gets_no_transient_evidence_from_other_steps():
    from scripts.releases import retry_policy

    js_name = "Full CI pipeline / JS & TS checks / JS & TS checks (2/2)"
    # A 502 the setup step recovered from; the failing step (10:01-10:05) printed nothing.
    setup_502 = "2026-10-21T10:00:03.0000000Z Warning: 502 Bad Gateway while restoring cache\n"
    decision = retry_policy.classify_attempt(
        [_failed_job(js_name, job_id=80), *_summary_gates_failed()], read_log=lambda _id: setup_502,
    )
    assert not decision.retryable
    assert decision.non_retryable[0].kind is retry_policy.FailureKind.DETERMINISTIC

    # A log without timestamps cannot be scoped to a step, so the whole of it is still judged.
    unscoped = retry_policy.classify_attempt(
        [_failed_job(js_name, job_id=81), *_summary_gates_failed()],
        read_log=lambda _id: "Warning: 502 Bad Gateway while restoring cache\n",
    )
    assert unscoped.retryable and unscoped.failures[0].kind is retry_policy.FailureKind.TRANSIENT_LOG


def test_mixed_flaky_and_deterministic_failures_burn_immediately_while_advisory_jobs_do_not():
    from scripts.releases import retry_policy

    e2e_job = _failed_job("Full CI pipeline / Python tests / e2e", job_id=1)
    lint_job = _failed_job("Full CI pipeline / Python lints / Python lints", job_id=2)
    build_job = _failed_job("Build signed release candidates (win32-x64) / bundled win32-x64", job_id=3)
    advisory_job = _failed_job("Purge CDN77 for the files this release updated", job_id=4)

    mixed = retry_policy.classify_attempt(
        [e2e_job, lint_job, *_summary_gates_failed()],
        read_log=lambda _id: "ruff check failed: F841 unused variable\n",
    )
    assert not mixed.retryable
    assert [item.name for item in mixed.non_retryable] == [lint_job["name"]]
    assert lint_job["name"] in mixed.reason and e2e_job["name"] not in mixed.reason

    transient_build = retry_policy.classify_attempt(
        [e2e_job, build_job, *_summary_gates_failed()],
        read_log=lambda _id: "2026-10-21T10:02:00Z HTTP 503 Service Unavailable from R2\n",
    )
    assert transient_build.retryable

    with_advisory = retry_policy.classify_attempt(
        [e2e_job, advisory_job, *_summary_gates_failed()],
        read_log=lambda _id: (_ for _ in ()).throw(AssertionError("advisory job should not read logs")),
    )
    assert with_advisory.retryable


def test_standalone_aggregator_and_gate_failures_are_judged_directly():
    from scripts.releases import retry_policy

    install_e2e = _failed_job(
        "Install and update E2E / windows: installer-script -> hermes-update (v1.0.0 -> HEAD) / e2e", job_id=10,
    )
    manifest = _failed_job("Stage verified stable candidate artifacts", job_id=11)
    burned = retry_policy.classify_attempt(
        [install_e2e, manifest, *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Candidate manifest targets differ from claim\n",
    )
    assert not burned.retryable
    assert [item.name for item in burned.non_retryable] == ["Stage verified stable candidate artifacts"]

    transient_manifest = retry_policy.classify_attempt(
        [install_e2e, manifest, *_summary_gates_failed()],
        read_log=lambda _id: "2026-10-21T10:02:00Z HTTP error 502 Bad Gateway\n",
    )
    assert transient_manifest.retryable

    only_complete = [_failed_job("Stable release is green", job_id=12)]
    assert not retry_policy.classify_attempt(
        only_complete, read_log=lambda _id: "ValueError: Candidate manifest digest mismatch\n",
    ).retryable
    assert retry_policy.classify_attempt(
        only_complete, read_log=lambda _id: "2026-10-21T10:02:00Z 504 Gateway Timeout\n",
    ).retryable


def test_cascading_aggregator_chains_do_not_burn_when_upstream_gate_timed_out():
    """Two-gate and transitive chains: a timeout in an upstream aggregator or prerequisite
    explains downstream ``candidate-manifest`` / phase-gate failures so the attempt retries."""
    from scripts.releases import retry_policy

    phase_gate = "Build signed release candidates (darwin-arm64) / Stable bundle phase completed"
    build_result = "Build signed release candidates (darwin-arm64) / bundled darwin-arm64 result"
    manifest = "Stage verified stable candidate artifacts"
    archive_inputs = "Archive pinned PM inputs"

    # 1. Two-gate chain: candidate phase gate times out after build jobs passed, causing
    #    candidate-manifest to fail require_success. Only the timeout is root -> retryable.
    two_gate = retry_policy.classify_attempt(
        [_failed_job(phase_gate, job_id=20, conclusion="timed_out"),
         _failed_job(manifest, job_id=21, step_name="Stage verified stable candidate artifacts"),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Release blocked: candidates-darwin-arm64=failure\n",
    )
    assert two_gate.retryable
    assert [(item.name, item.kind) for item in two_gate.failures] == [
        (phase_gate, retry_policy.FailureKind.INFRA_TIMEOUT),
    ]

    # 2. Three-gate chain: intra-workflow result aggregator times out -> phase gate fails ->
    #    candidate-manifest fails. Only the upstream result aggregator timeout is root.
    three_gate = retry_policy.classify_attempt(
        [_failed_job(build_result, job_id=22, conclusion="timed_out"),
         _failed_job(phase_gate, job_id=23),
         _failed_job(manifest, job_id=24),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Release blocked\n",
    )
    assert three_gate.retryable
    assert [(item.name, item.kind) for item in three_gate.failures] == [
        (build_result, retry_policy.FailureKind.INFRA_TIMEOUT),
    ]

    # 3. Transitive skip cascade: archive-inputs times out -> candidates-* skip ->
    #    candidate-manifest fails require_success. Only archive-inputs timeout is root.
    transitive_skip = retry_policy.classify_attempt(
        [_failed_job(archive_inputs, job_id=25, conclusion="timed_out"),
         _failed_job(manifest, job_id=26),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: Release blocked: candidates-darwin-arm64=skipped\n",
    )
    assert transitive_skip.retryable
    assert [(item.name, item.kind) for item in transitive_skip.failures] == [
        (archive_inputs, retry_policy.FailureKind.INFRA_TIMEOUT),
    ]

    # 4. Deterministic failure in the upstream phase gate still burns and blames only that gate.
    deterministic_gate = retry_policy.classify_attempt(
        [_failed_job(phase_gate, job_id=27),
         _failed_job(manifest, job_id=28),
         *_summary_gates_failed()],
        read_log=lambda _id: "ValueError: missing expected handoff receipt\n",
    )
    assert not deterministic_gate.retryable
    assert [item.name for item in deterministic_gate.non_retryable] == [phase_gate]


def test_summary_gate_failing_beside_a_failure_it_does_not_wait_on_is_judged():
    from scripts.releases import retry_policy

    # Docker publication times out; acceptance, which does not wait on it, fails on its own.
    docker_publish = _failed_job("Publish tested Docker image / Publish tested Docker image (slim/amd64)",
                                 job_id=40, conclusion="cancelled")
    acceptance = _failed_job("All release acceptance checks pass", job_id=41, step_name="Run gate")
    publication = _failed_job("All artifact publication succeeded", job_id=42, step_name="Run gate")
    complete = _failed_job("Stable release is green", job_id=43, step_name="Run gate")
    deterministic_log = lambda _id: "ValueError: candidate manifest digest mismatch\n"

    burned = retry_policy.classify_attempt(
        [docker_publish, acceptance, publication, complete], read_log=deterministic_log,
    )
    assert not burned.retryable
    assert [item.name for item in burned.non_retryable] == [acceptance["name"]]

    # The timeout alone fails only the gates that wait on it, so the attempt still retries.
    retried = retry_policy.classify_attempt([docker_publish, publication, complete], read_log=deterministic_log)
    assert retried.retryable, retried.reason
    assert [item.name for item in retried.failures] == [docker_publish["name"]]

    # A waived leg excuses the matrix gate it turned red, and that gate does not explain acceptance.
    leg = "Install and update E2E / windows: installer-script -> hermes-update (v0.22.0 -> HEAD) / e2e"
    source_legs = [
        {"id": 50 + index, "name": f"Install and update E2E / {os_name}: installer-script -> installer-script "
                                   f"(v0.22.0 -> HEAD) / {job}", "conclusion": "success"}
        for index, (os_name, job) in enumerate((("linux", "install & update"), ("macos", "install & update"),
                                                ("windows", "e2e")))
    ]
    waived = retry_policy.classify_attempt(
        [_failed_job(leg, job_id=44), _failed_job("Install and update E2E / Source matrix gate", job_id=45),
         *source_legs, acceptance, complete],
        read_log=deterministic_log,
        waivers=[{"runId": 77, "jobs": {"install-e2e": [leg]}}],
        run_id=77,
    )
    assert not waived.retryable
    assert [item.name for item in waived.non_retryable] == [acceptance["name"]]


def test_waived_deterministic_leg_does_not_burn_attempt_when_green_or_alongside_e2e_flake():
    from scripts.releases import retry_policy, sequencer

    commit = "a" * 40
    waiver_record = {
        "schema": 1, "version": "0.22.1", "attempt": 1, "attemptRef": "rc.1-v0.22.1",
        "runId": 77, "runAttempt": 1, "jobs": {"nix": ["nix / nix flake check"]},
        "reason": "nix cache blip", "waivedBy": "maint",
    }
    tags = {
        "rc.1-v0.22.1": ("1" * 40, commit, _claim_message("0.22.1", 1, commit)),
        "waived-rc.1-v0.22.1-1": ("2" * 40, commit, waiver_record),
    }
    draft = {"id": 9, "tag_name": "rc.1-v0.22.1", "draft": True, "prerelease": False}
    red_attempt_2 = {
        "id": 77, "run_attempt": 2, "status": "completed", "conclusion": "failure",
        "head_branch": "rc.1-v0.22.1", "head_sha": commit,
    }
    green_jobs = {
        77: [
            _failed_job("nix / nix flake check", job_id=1),
            {"id": 2, "name": "All release acceptance checks pass", "conclusion": "success"},
            {"id": 3, "name": "Stable release is green", "conclusion": "success"},
        ]
    }
    (record,) = sequencer.discover(
        "example/project",
        _discover_run(tags, releases=[draft], workflow_runs=[red_attempt_2], run_jobs=green_jobs),
    )
    assert record["state"] == "green" and record["retry"] is None and record["burn_reason"] is None

    waived_plus_e2e = retry_policy.classify_attempt(
        [_failed_job("nix / nix flake check", job_id=1),
         _failed_job("Full CI pipeline / Python tests / e2e", job_id=2),
         *_summary_gates_failed()],
        waivers=[waiver_record],
        run_id=77,
        read_log=lambda _id: (_ for _ in ()).throw(AssertionError("waived and E2E jobs need no log read")),
    )
    assert waived_plus_e2e.retryable

    waived_but_complete_red = retry_policy.classify_attempt(
        [_failed_job("nix / nix flake check", job_id=1),
         _failed_job("Stable release is green", job_id=2)],
        waivers=[waiver_record],
        run_id=77,
        read_log=lambda _id: "ValueError: archive digest mismatch\n",
    )
    assert not waived_but_complete_red.retryable
    assert [item.name for item in waived_but_complete_red.non_retryable] == ["Stable release is green"]


def test_latest_job_details_paginates_retries_502_and_steps_down_page_size():
    from urllib.parse import parse_qs, urlsplit

    from scripts.releases import waiver

    total_jobs = [{"id": i, "name": f"job-{i}", "conclusion": "success"} for i in range(1, 121)]
    calls = []
    page2_failures_left = [1]

    def run_transient_502(argv):
        calls.append(argv[-1])
        qs = parse_qs(urlsplit(argv[-1]).query)
        per_page, page = int(qs["per_page"][0]), int(qs["page"][0])
        if per_page == 50 and page == 2 and page2_failures_left[0] > 0:
            page2_failures_left[0] -= 1
            raise subprocess.CalledProcessError(1, argv)
        start = (page - 1) * per_page
        return json.dumps({"total_count": len(total_jobs), "jobs": total_jobs[start:start + per_page]})

    fetched = waiver.latest_job_details("example/project", 48634454811, run_transient_502, sleep=lambda _: None)
    assert len(fetched) == 120
    assert calls == [
        "repos/example/project/actions/runs/48634454811/jobs?filter=latest&per_page=50&page=1",
        "repos/example/project/actions/runs/48634454811/jobs?filter=latest&per_page=50&page=2",
        "repos/example/project/actions/runs/48634454811/jobs?filter=latest&per_page=50&page=2",
        "repos/example/project/actions/runs/48634454811/jobs?filter=latest&per_page=50&page=3",
    ]

    fallback_calls = []

    def run_persistent_large_page_502(argv):
        fallback_calls.append(argv[-1])
        qs = parse_qs(urlsplit(argv[-1]).query)
        per_page, page = int(qs["per_page"][0]), int(qs["page"][0])
        if per_page >= 25 and page == 2:
            raise subprocess.CalledProcessError(1, argv)
        start = (page - 1) * per_page
        return json.dumps({"total_count": len(total_jobs), "jobs": total_jobs[start:start + per_page]})

    fetched_fallback = waiver.latest_job_details(
        "example/project", 48634454811, run_persistent_large_page_502, sleep=lambda _: None,
    )
    assert [job["id"] for job in fetched_fallback] == list(range(1, 121))
    assert any("per_page=25&page=1" in endpoint for endpoint in fallback_calls)
    assert any("per_page=10&page=1" in endpoint for endpoint in fallback_calls)

    with pytest.raises(subprocess.CalledProcessError):
        waiver.latest_job_details(
            "example/project", 48634454811,
            lambda argv: (_ for _ in ()).throw(subprocess.CalledProcessError(1, argv)),
            sleep=lambda _: None,
        )


def test_latest_jobs_delegates_to_latest_job_details_and_steps_down_on_502():
    from scripts.releases import waiver

    seen = []

    def run(argv):
        seen.append(argv[-1])
        if "per_page=10" not in argv[-1]:
            raise subprocess.CalledProcessError(1, argv)
        return json.dumps({
            "total_count": 2,
            "jobs": [
                {"id": 1, "name": "Stable release is green", "conclusion": "success"},
                {"id": 2, "name": "nix / nix flake check", "conclusion": "failure"},
            ],
        })

    result = waiver.latest_jobs("example/project", 48634454811, run, sleep=lambda _: None)
    assert result == {"Stable release is green": "success", "nix / nix flake check": "failure"}
    assert any("per_page=50&page=1" in endpoint for endpoint in seen)
    assert any("per_page=25&page=1" in endpoint for endpoint in seen)
    assert seen[-1] == "repos/example/project/actions/runs/48634454811/jobs?filter=latest&per_page=10&page=1"


def test_no_jobs_api_calls_for_abandoned_published_green_in_progress_or_exhausted_runs():
    from scripts.releases import retry_policy
    from scripts.releases.sequencer import classify_runs, discover

    commit = "a" * 40
    tags_live = {
        "rc.1-v0.21.5": ("1" * 40, commit, _claim_message("0.21.5", 1, commit, epoch=1_790_000_001)),
        "v0.21.5": ("2" * 40, commit, _final_message("0.21.5", 1, commit, release_id=1, epoch=1_790_000_001)),
        "rc.1-v0.21.6": ("3" * 40, commit, _claim_message("0.21.6", 1, commit, epoch=1_790_000_002)),
        "abandoned-rc.1-v0.21.6": ("4" * 40, commit, {}),
        "rc.2-v0.21.6": ("5" * 40, commit, _claim_message("0.21.6", 2, commit, epoch=1_790_000_003)),
    }
    releases = [{"id": 1, "tag_name": "v0.21.5", "draft": False, "prerelease": False,
                 "published_at": "2026-09-22T01:00:00Z"}]
    in_progress = {"id": 99, "status": "in_progress", "conclusion": None, "run_attempt": 1,
                   "head_branch": "rc.2-v0.21.6", "head_sha": commit}
    abandoned_failed = {"id": 88, "status": "completed", "conclusion": "failure", "run_attempt": 1,
                        "head_branch": "rc.1-v0.21.6", "head_sha": commit}
    records = discover("example/project", _discover_run(
        tags_live, releases=releases, workflow_runs=[abandoned_failed, in_progress],
    ))
    assert [(r["claim_tag"], r["state"]) for r in records] == [
        ("rc.1-v0.21.5", "published"),
        ("rc.1-v0.21.6", "burned"),
        ("rc.2-v0.21.6", "running"),
    ]

    failed_attempt_1 = {"id": 55, "status": "completed", "conclusion": "failure", "run_attempt": 1}
    assert classify_runs([failed_attempt_1], retry_decision=retry_policy.RetryDecision(False, "lint")) == ("burned", None)
    assert classify_runs([failed_attempt_1], retry_decision=retry_policy.RetryDecision(True, "e2e")) == (
        "running", {"run_id": 55, "attempt": 1},
    )
