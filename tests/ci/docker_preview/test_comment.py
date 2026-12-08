"""The PR keeps one preview comment, written only by github-actions[bot], whose "Latest" block
names the image of the PR's current head and never an older commit's.

Canned GitHub API (``publish_fakes``); no network.
"""
import json
import re

import pytest

from scripts.ci.docker_preview import publish
from tests.ci.docker_preview.publish_fakes import PR, REPOSITORY, Canned, cli, pull, serve

OLD = "1" * 40
NEW = "2" * 40
OLD_TAG = f"v0.23.3-pr{PR}-{OLD[:7]}"
NEW_TAG = f"v0.23.3-pr{PR}-{NEW[:7]}"
BOT = {"login": "github-actions[bot]", "type": "Bot"}
HUMAN = {"login": "someone", "type": "User"}
COMMENTS = f"/repos/{REPOSITORY}/issues/{PR}/comments"


def api(head, comments=()):
    """A PR whose head is ``head``, with ``comments``; POST and PATCH are recorded."""
    return Canned({
        ("GET", f"/repos/{REPOSITORY}/pulls/{PR}"): (200, pull(head)),
        ("GET", COMMENTS): (200, list(comments)),
        ("POST", COMMENTS): (201, {"id": 900}),
        **{("PATCH", f"/repos/{REPOSITORY}/issues/comments/{c['id']}"): (200, {"id": c["id"]}) for c in comments},
    })


def writes(github):
    return [(method, path, body) for method, path, body in github.calls if method in ("POST", "PATCH")]


def post(github, tag, head_sha):
    return publish.comment(tag, pr=PR, head_sha=head_sha, github=github, repository=REPOSITORY)


def only_write(github):
    """The one comment write (POST or PATCH) the publish made."""
    made = writes(github)
    assert len(made) == 1, made
    return made[0]


def body_after(github):
    return only_write(github)[2]["body"]


def history(body):
    """The machine-readable history the comment carries (display only, never trusted)."""
    found = re.search(r"<!-- hermes-preview-image-history (.*) -->", body)
    assert found is not None, body
    return json.loads(found.group(1))


def latest_block(body):
    """The text before "Earlier builds": what the comment says is current."""
    return body.split("Earlier builds")[0]


def test_the_first_publish_creates_the_comment_with_both_tags(tmp_path):
    github = api(NEW)

    post(github, NEW_TAG, NEW)

    method, path, _ = only_write(github)
    assert (method, path) == ("POST", COMMENTS)
    body = body_after(github)
    assert body.startswith("<!-- hermes-preview-image -->")
    assert f"`nousresearch/hermes-agent:{NEW_TAG}`" in latest_block(body)
    assert f"`nousresearch/hermes-agent:{NEW_TAG}-desktop`" in latest_block(body)


def test_the_comment_says_what_the_preview_is_and_when_it_goes_away():
    github = api(NEW)

    post(github, NEW_TAG, NEW)

    body = " ".join(body_after(github).split())
    # How to use it on staging, from which commit and base.
    assert "Built and tested like a release from 2222222 on 0.23.3." in body
    assert "Previews" in body and "My preview build" in body
    # A preview is its base release to Portal's gates.
    assert "counts as its base release, 0.23.3" in body
    assert "staging's minimum lowered or `AGENT_WEBAPP_PREVIEW_IMAGE`" in body
    # Deletion, and what it does to agents still on it.
    assert "listed for deletion 14 days after this PR closes" in body
    assert "stop working once it is deleted" in body
    # A superseded commit gets nothing.
    assert "pushed before its build finishes gets no image" in body


def bot_comment(latest, earlier=(), comment_id=500, user=BOT):
    history = json.dumps({"latest": latest, "earlier": list(earlier)})
    return {"id": comment_id, "user": user,
            "body": f"<!-- hermes-preview-image -->\nold text\n<!-- hermes-preview-image-history {history} -->"}


def test_one_sticky_comment_by_the_bot_only():
    # A human comment that carries the marker is not ours to edit; the bot's own is updated.
    human = {**bot_comment(OLD_TAG, comment_id=100, user=HUMAN)}
    other_bot = {"id": 200, "user": BOT, "body": "<!-- hermes-ci-review-bot -->\nCI"}
    ours = bot_comment(OLD_TAG, comment_id=300)
    github = api(NEW, [human, other_bot, ours])

    post(github, NEW_TAG, NEW)

    method, path, _ = only_write(github)
    assert (method, path) == ("PATCH", f"/repos/{REPOSITORY}/issues/comments/300")


def test_a_human_comment_with_the_marker_gets_a_comment_of_the_bots_own():
    github = api(NEW, [bot_comment(OLD_TAG, comment_id=100, user=HUMAN)])

    post(github, NEW_TAG, NEW)

    method, path, body = only_write(github)
    assert (method, path) == ("POST", COMMENTS)
    # Nothing from the human's comment is carried over.
    assert OLD_TAG not in body["body"]


def test_a_new_head_becomes_latest_and_the_previous_one_moves_to_earlier():
    github = api(NEW, [bot_comment(OLD_TAG)])

    post(github, NEW_TAG, NEW)

    body = body_after(github)
    assert NEW_TAG in latest_block(body) and OLD_TAG not in latest_block(body)
    assert OLD_TAG in body.split("Earlier builds")[1]


def test_older_commit_never_replaces_the_latest_block():
    # The older commit's publish finishes after the newer one's: the PR head is NEW by now.
    github = api(NEW, [bot_comment(NEW_TAG)])

    post(github, OLD_TAG, OLD)

    body = body_after(github)
    assert NEW_TAG in latest_block(body) and OLD_TAG not in latest_block(body)
    assert OLD_TAG in body.split("Earlier builds")[1]


def test_a_build_of_a_head_that_already_moved_on_is_listed_as_earlier_only():
    github = api(NEW)

    post(github, OLD_TAG, OLD)

    body = body_after(github)
    assert OLD_TAG not in latest_block(body)
    assert OLD_TAG in body.split("Earlier builds")[1]


def test_the_history_in_a_comment_is_display_only():
    # Names that are not this PR's slim previews never come back, whatever the comment says.
    earlier = ["stable", f"v0.23.3-pr99-{OLD[:7]}", f"{OLD_TAG}-amd64", f"{OLD_TAG}-desktop", 7, None]
    github = api(NEW, [bot_comment(OLD_TAG, earlier=earlier)])

    post(github, NEW_TAG, NEW)

    body = body_after(github)
    assert "stable" not in body
    assert "pr99" not in body
    assert f"{OLD_TAG}-amd64" not in body
    assert history(body) == {"latest": NEW_TAG, "earlier": [OLD_TAG]}


def test_publishing_the_same_tag_again_lists_it_once():
    github = api(NEW, [bot_comment(NEW_TAG, earlier=[OLD_TAG])])

    post(github, NEW_TAG, NEW)

    assert history(body_after(github)) == {"latest": NEW_TAG, "earlier": [OLD_TAG]}


@pytest.mark.parametrize("tag", ["stable", "v0.23.3", f"{NEW_TAG}-desktop", f"{NEW_TAG}-amd64"])
def test_the_comment_names_only_a_slim_preview_tag(tag):
    github = api(NEW)

    with pytest.raises(ValueError, match="not a preview tag"):
        post(github, tag, NEW)
    assert github.calls == []


@pytest.mark.parametrize("tag", [pytest.param(f"v0.23.3-pr99-{NEW[:7]}", id="another PR's tag"),
                                 pytest.param(OLD_TAG, id="another commit's tag")])
def test_the_comment_refuses_a_tag_of_another_pr_or_commit_before_the_api(tag):
    github = api(NEW)

    with pytest.raises(publish.PublishRefused, match="not PR"):
        post(github, tag, NEW)
    assert github.calls == []


def test_comment_cli_posts_the_comment():
    github = api(NEW)
    with serve(github) as url:
        ran = cli("comment", "--tag", NEW_TAG, "--pr", str(PR), "--head-sha", NEW, env={"GITHUB_API_URL": url})

    assert ran.returncode == 0, ran.stderr
    method, path, body = only_write(github)
    assert (method, path) == ("POST", COMMENTS)
    assert NEW_TAG in body["body"]


def test_an_older_build_published_again_is_listed_once():
    github = api(NEW, [bot_comment(NEW_TAG, earlier=[OLD_TAG])])

    post(github, OLD_TAG, OLD)

    assert history(body_after(github)) == {"latest": NEW_TAG, "earlier": [OLD_TAG]}


def test_a_comment_write_github_refuses_fails_the_job():
    github = api(NEW)
    github.routes[("POST", COMMENTS)] = (403, None)

    with pytest.raises(RuntimeError, match="HTTP 403"):
        post(github, NEW_TAG, NEW)


# Anyone with write access can edit the bot's comment, and a PR's own workflow can post one.
MALFORMED_HISTORIES = [
    pytest.param('{"latest": null, "earlier": ["x --> y"]}', id="--> inside a value"),
    pytest.param("not json", id="invalid JSON"),
    pytest.param("[1, 2]", id="a list"),
    pytest.param('"text"', id="a string"),
    pytest.param('{"latest": null, "earlier": 5}', id="earlier is a number"),
]


def comment_with_history(raw):
    return {"id": 512, "user": BOT,
            "body": f"<!-- hermes-preview-image -->\nold text\n<!-- hermes-preview-image-history {raw} -->"}


@pytest.mark.parametrize("raw", MALFORMED_HISTORIES)
def test_a_malformed_history_starts_again_from_an_empty_one(raw):
    github = api(NEW, [comment_with_history(raw)])

    try:
        action = post(github, NEW_TAG, NEW)
    except (ValueError, AttributeError, TypeError) as crash:
        action = crash
    assert action == "updated"
    assert history(body_after(github)) == {"latest": NEW_TAG, "earlier": []}


@pytest.mark.parametrize("raw", MALFORMED_HISTORIES)
def test_a_malformed_history_is_reported_as_a_warning(raw, capsys):
    post(api(NEW, [comment_with_history(raw)]), NEW_TAG, NEW)

    lines = capsys.readouterr().out.splitlines()
    # One workflow warning of fixed text: nothing from the comment reaches the log.
    assert [line.split("::")[1] for line in lines] == ["warning title=Preview comment"]


def test_a_readable_history_gives_no_warning(capsys):
    post(api(NEW, [bot_comment(OLD_TAG)]), NEW_TAG, NEW)

    assert capsys.readouterr().out == ""


def test_the_first_comment_gives_no_warning(capsys):
    post(api(NEW), NEW_TAG, NEW)

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("tag,head_sha", [pytest.param(NEW_TAG, NEW, id="the PR head"),
                                          pytest.param(OLD_TAG, OLD, id="an older commit")])
def test_the_comment_names_who_approved_the_publish(tag, head_sha):
    github = api(NEW)

    publish.comment(tag, pr=PR, head_sha=head_sha, github=github, repository=REPOSITORY,
                    approved_by="octocat, hubot")

    body = " ".join(body_after(github).split())
    assert f"`{tag}` was published after approval by octocat, hubot." in body


def test_comment_cli_names_the_approver():
    github = api(NEW)
    with serve(github) as url:
        ran = cli("comment", "--tag", NEW_TAG, "--pr", str(PR), "--head-sha", NEW, "--approved-by", "octocat",
                  env={"GITHUB_API_URL": url})

    assert ran.returncode == 0, ran.stderr
    assert f"`{NEW_TAG}` was published after approval by octocat." in only_write(github)[2]["body"]


@pytest.mark.parametrize("tag,head_sha", [pytest.param(NEW_TAG, NEW, id="the PR head"),
                                          pytest.param(OLD_TAG, OLD, id="an older commit")])
def test_a_comment_without_an_approval_in_this_run_names_no_approver(tag, head_sha):
    # decide found both lists already on Docker Hub: nothing was approved in this run.
    github = api(NEW)

    post(github, tag, head_sha)

    assert "approval" not in body_after(github)
