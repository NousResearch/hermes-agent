"""The trusted publish decides from the API run object, the PR as it is now and main's git
history, never from anything the PR's build run produced.

Canned GitHub and Docker Hub answers (``publish_fakes``) and a ``tmp_path`` git repository; no
network.
"""
import pytest

from scripts.ci.docker_preview import publish
from tests.ci.docker_preview.publish_fakes import (
    PR,
    REPOSITORY,
    Canned,
    cli,
    git,
    github_for,
    hub_with,
    jobs,
    make_repo,
    pull,
    run_object,
    serve,
)


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path / "repo")


def run_decide(repo, run=None, *, github=None, hub=None):
    return publish.decide(
        run if run is not None else run_object(repo["head"]),
        repository=REPOSITORY,
        github=github if github is not None else github_for(repo["head"], repo["tag"]),
        hub=hub if hub is not None else hub_with(),
        repo=repo["path"],
    )


@pytest.mark.parametrize("overrides,reason", [
    pytest.param({"event": "push"}, "pull_request", id="not a pull_request run"),
    pytest.param({"conclusion": "failure"}, "success", id="build failed"),
    pytest.param({"conclusion": "cancelled"}, "success", id="build cancelled"),
    pytest.param({"head_repository": {"full_name": "someone/hermes-agent"}}, "someone/hermes-agent", id="fork"),
    pytest.param({"path": ".github/workflows/other.yml"}, "other.yml", id="another workflow with the same name"),
    pytest.param({"pull_requests": []}, "exactly one pull request", id="no PR (a fork run)"),
    pytest.param({"pull_requests": [{"number": PR}, {"number": 99}]}, "exactly one pull request", id="two PRs"),
])
def test_runs_that_are_not_a_passed_same_repo_preview_build_are_skipped(repo, overrides, reason):
    github = github_for(repo["head"], repo["tag"])

    decision = run_decide(repo, run_object(repo["head"], **overrides), github=github)

    assert (decision.publish, decision.comment) == (False, False)
    assert reason in decision.reason
    # Nothing about the PR is read for a run that is not ours.
    assert github.calls == []


@pytest.mark.parametrize("overrides", [
    pytest.param({"pull_requests": [{"number": str(PR)}]}, id="PR number as a string"),
    pytest.param({"pull_requests": [{"number": True}]}, id="PR number as a boolean"),
    pytest.param({"pull_requests": [{}]}, id="PR number missing"),
    pytest.param({"head_sha": "--upload-pack=touch"}, id="head SHA that is a git option"),
    pytest.param({"head_sha": None}, id="head SHA missing"),
    pytest.param({"id": "4242"}, id="run id as a string"),
])
def test_a_malformed_run_object_is_refused_loudly(repo, overrides):
    github = github_for(repo["head"], repo["tag"])

    with pytest.raises(publish.PublishRefused, match="malformed"):
        run_decide(repo, run_object(repo["head"], **overrides), github=github)
    assert github.calls == []


OTHER_SHA = "f" * 40


@pytest.mark.parametrize("change,reason", [
    pytest.param(lambda head: {"state": "closed"}, "closed", id="PR closed"),
    pytest.param(lambda head: {"head": {"sha": OTHER_SHA, "repo": {"full_name": REPOSITORY}}}, OTHER_SHA,
                 id="head moved"),
    pytest.param(lambda head: {"head": {"sha": head, "repo": {"full_name": "someone/hermes-agent"}}},
                 "someone/hermes-agent", id="head repository is a fork"),
    pytest.param(lambda head: {"head": {"sha": head, "repo": None}}, "None", id="head repository deleted"),
    pytest.param(lambda head: {"labels": [{"name": "bug"}]}, "preview-image", id="label gone"),
    pytest.param(lambda head: {"labels": []}, "preview-image", id="no labels"),
])
def test_publishes_only_for_an_open_labelled_same_repo_pr_at_its_head(repo, change, reason):
    pr = pull(repo["head"], **change(repo["head"]))

    with pytest.raises(publish.PublishRefused, match=reason):
        publish.require_open_labelled_head(github_for(repo["head"], repo["tag"], pr=pr), REPOSITORY, PR,
                                           repo["head"])
    decision = run_decide(repo, github=github_for(repo["head"], repo["tag"], pr=pr))
    assert (decision.publish, decision.comment) == (False, False)
    assert reason in decision.reason


def test_the_pr_check_reads_the_pr_as_it_is_now(repo):
    github = github_for(repo["head"], repo["tag"])

    assert publish.require_open_labelled_head(github, REPOSITORY, PR, repo["head"]) == pull(repo["head"])
    assert github.calls == [("GET", f"/repos/{REPOSITORY}/pulls/{PR}", None)]


def test_an_unreadable_pr_fails_loudly(repo):
    with pytest.raises(RuntimeError, match="HTTP 404"):
        publish.require_open_labelled_head(Canned(), REPOSITORY, PR, repo["head"])


def test_tag_base_and_stamp_version_come_from_the_api_and_mains_git(repo):
    decision = run_decide(repo)

    assert (decision.pr, decision.head_sha) == (PR, repo["head"])
    assert (decision.tag, decision.base, decision.version) == (repo["tag"], "0.23.3", repo["version"])


def test_a_release_tag_on_the_pr_head_never_becomes_the_stamp_version(repo):
    # A same-repo author can push v9.9.9 onto the PR head; the build then stamps 9.9.9.
    git(repo["path"], "tag", "v9.9.9", repo["head"])

    assert publish.trusted_version(repo["path"], repo["head"], "0.23.3") == repo["version"]
    assert run_decide(repo).version == repo["version"]


def test_a_head_at_its_release_commit_stamps_exactly_the_release(repo):
    release = git(repo["path"], "rev-parse", "v0.23.3")
    github = github_for(release, f"v0.23.3-pr{PR}-{release[:7]}")

    assert publish.trusted_version(repo["path"], release, "0.23.3") == "0.23.3"
    decision = run_decide(repo, run_object(release), github=github)
    assert (decision.tag, decision.version) == (f"v0.23.3-pr{PR}-{release[:7]}", "0.23.3")


def test_a_passed_build_with_its_four_archives_publishes(repo):
    decision = run_decide(repo)

    assert (decision.publish, decision.comment, decision.notice) == (True, True, None)


def archive_names(tag):
    return [f"docker-test-image-{variant}-{arch}-{tag}" for variant in ("slim", "desktop")
            for arch in ("amd64", "arm64")]


def with_artifacts(*entries):
    return {"total_count": len(entries), "artifacts": list(entries)}


@pytest.mark.parametrize("change", [
    pytest.param(lambda names: [{"name": name, "expired": False} for name in names[1:]], id="one archive missing"),
    pytest.param(lambda names: [{"name": name, "expired": index == 2} for index, name in enumerate(names)],
                 id="one archive expired"),
    pytest.param(lambda names: [], id="no archives (the run built nothing)"),
])
def test_missing_artifacts_skip_quietly(repo, change):
    entries = change(archive_names(repo["tag"]))
    github = github_for(repo["head"], repo["tag"], run_artifacts=with_artifacts(*entries))

    decision = run_decide(repo, github=github)

    assert (decision.publish, decision.comment, decision.notice) == (False, False, None)
    assert "docker-test-image-" in decision.reason


@pytest.mark.parametrize("built_tag", [
    pytest.param(lambda repo: f"v0.23.3-pr99-{repo['sha7']}", id="another PR's tag"),
    pytest.param(lambda repo: f"v0.23.3-pr{PR}-abcdef1", id="another commit's tag"),
    # On another base too: still not this build, so no base notice either.
    pytest.param(lambda repo: f"v0.23.2-pr99-{repo['sha7']}", id="another PR's tag on another base"),
    pytest.param(lambda repo: f"v0.23.2-pr{PR}-abcdef1", id="another commit's tag on another base"),
    pytest.param(lambda repo: "v0.23.3", id="a release tag"),
])
def test_tag_comes_from_trusted_data_not_the_artifact(repo, built_tag):
    # The build run is PR code: whatever it named its archives, decide reads only the four names
    # it rendered itself, and finds none.
    entries = [{"name": name, "expired": False} for name in archive_names(built_tag(repo))]
    entries.append({"name": None, "expired": False})
    github = github_for(repo["head"], repo["tag"], run_artifacts=with_artifacts(*entries))

    decision = run_decide(repo, github=github)

    assert (decision.publish, decision.notice, decision.tag) == (False, None, repo["tag"])


def test_a_build_on_another_base_is_a_visible_notice(repo):
    # Main's git now gives another base than the build saw (a release tag moved): say so, naming
    # both, instead of skipping as if the run built nothing.
    built = f"v0.23.2-pr{PR}-{repo['sha7']}"
    entries = [{"name": name, "expired": False} for name in archive_names(built)]
    github = github_for(repo["head"], repo["tag"], run_artifacts=with_artifacts(*entries))

    decision = run_decide(repo, github=github)

    assert (decision.publish, decision.comment) == (False, False)
    assert decision.notice is not None
    assert "0.23.2" in decision.notice and "0.23.3" in decision.notice


def build_jobs(change):
    data = jobs()
    change(data["jobs"])
    return data


def job(jobs_list, name):
    return next(entry for entry in jobs_list if entry["name"] == name)


SLIM_AMD64 = "image / Build and test image (slim/amd64)"
GATE = "image / Docker phase requirements met"


@pytest.mark.parametrize("change", [
    pytest.param(lambda js: job(js, SLIM_AMD64)["steps"][1].update(conclusion="skipped"), id="tests skipped"),
    pytest.param(lambda js: job(js, SLIM_AMD64)["steps"].pop(1), id="tests step missing"),
    pytest.param(lambda js: job(js, SLIM_AMD64).update(conclusion="failure"), id="build job failed"),
    pytest.param(lambda js: js.remove(job(js, "image / Build and test image (desktop/arm64)")),
                 id="build job missing"),
    pytest.param(lambda js: job(js, GATE).update(conclusion="failure"), id="phase gate failed"),
    pytest.param(lambda js: js.remove(job(js, GATE)), id="phase gate missing"),
])
def test_untested_runs_are_refused(repo, change):
    # Catches an honest mistake such as a caller passing skip-tests; the run is PR code, so
    # this is no boundary against a malicious PR.
    github = github_for(repo["head"], repo["tag"], run_jobs=build_jobs(change))

    with pytest.raises(publish.PublishRefused, match="test"):
        run_decide(repo, github=github)


def test_already_published_skips_pushes(repo):
    hub = hub_with(repo["tag"], f"{repo['tag']}-desktop")

    decision = run_decide(repo, hub=hub)

    assert (decision.publish, decision.comment, decision.tag) == (False, True, repo["tag"])
    assert [path for _, path, _ in hub.calls] == [
        f"/v2/repositories/nousresearch/hermes-agent/tags/{repo['tag']}",
        f"/v2/repositories/nousresearch/hermes-agent/tags/{repo['tag']}-desktop"]


@pytest.mark.parametrize("present", [
    pytest.param(lambda tag: [tag], id="slim only"),
    pytest.param(lambda tag: [f"{tag}-desktop"], id="desktop only"),
])
def test_a_partial_earlier_publish_is_published_again(repo, present):
    decision = run_decide(repo, hub=hub_with(*present(repo["tag"])))

    assert (decision.publish, decision.comment) == (True, True)


def test_an_unreadable_hub_answer_fails_loudly(repo):
    hub = Canned({("GET", f"/v2/repositories/nousresearch/hermes-agent/tags/{repo['tag']}"): (500, None)})

    with pytest.raises(RuntimeError, match="HTTP 500"):
        run_decide(repo, hub=hub)


def test_label_actor_answer_a_lets_the_pr_author_label_their_own_pr():
    by_author = [{"event": "labeled", "label": {"name": "preview-image"}, "actor": {"login": "author"}}]

    assert publish.label_actor_allowed(by_author, "author") is True
    assert publish.label_actor_allowed([], "author") is True


@pytest.mark.xfail(strict=True, reason="Answer B is not chosen; flipping label_actor_allowed to it makes this pass")
def test_label_actor_answer_b_needs_someone_else_to_apply_the_label():
    by_author = [{"event": "labeled", "label": {"name": "preview-image"}, "actor": {"login": "author"}}]

    assert publish.label_actor_allowed(by_author, "author") is False


def test_decide_asks_the_label_actor_rule_with_the_prs_label_events(repo, monkeypatch):
    asked = []

    def refuse(events, pr_author):
        asked.append((events, pr_author))
        return False

    monkeypatch.setattr(publish, "label_actor_allowed", refuse)
    events = [{"event": "labeled", "label": {"name": "preview-image"}, "actor": {"login": "someone"}}]

    decision = run_decide(repo, github=github_for(repo["head"], repo["tag"], events=events))

    assert (decision.publish, decision.comment) == (False, False)
    assert "label" in decision.reason
    assert asked == [(events, "author")]


def decide_cli(repo, tmp_path, github, run=None):
    import json

    event = tmp_path / "event.json"
    event.write_text(json.dumps({"workflow_run": run if run is not None else run_object(repo["head"])}))
    output = tmp_path / "github-output"
    output.touch()
    with serve(github) as url:
        ran = cli("decide", "--event", str(event), "--github-output", str(output), "--repo", str(repo["path"]),
                  env={"GITHUB_API_URL": url})
    return ran, dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())


def test_decide_cli_writes_its_outputs_and_a_base_notice(repo, tmp_path):
    built = f"v0.23.2-pr{PR}-{repo['sha7']}"
    entries = [{"name": name, "expired": False} for name in archive_names(built)]

    ran, outputs = decide_cli(repo, tmp_path, github_for(repo["head"], repo["tag"], run_artifacts=with_artifacts(*entries)))

    assert ran.returncode == 0, ran.stderr
    assert outputs == {"publish": "false", "comment": "false", "pr": str(PR), "head-sha": repo["head"],
                       "tag": repo["tag"], "base": "0.23.3", "version": repo["version"]}
    notices = [line for line in ran.stdout.splitlines() if line.startswith("::notice")]
    assert len(notices) == 1 and "0.23.2" in notices[0] and "0.23.3" in notices[0]


def test_decide_cli_skips_a_fork_run_with_its_reason(repo, tmp_path):
    run = run_object(repo["head"], head_repository={"full_name": "someone/hermes-agent"})

    ran, outputs = decide_cli(repo, tmp_path, github_for(repo["head"], repo["tag"]), run=run)

    assert ran.returncode == 0, ran.stderr
    assert outputs == {"publish": "false", "comment": "false", "pr": "", "head-sha": "", "tag": "", "base": "",
                       "version": ""}
    assert "someone/hermes-agent" in ran.stdout
    assert "::notice" not in ran.stdout
