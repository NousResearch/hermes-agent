"""PR comments of a preview run: validation, exact bodies, the final state, and the three
comment subcommands (``ack`` posts, ``notify`` posts once, ``finish`` edits the ack by id).

Every request goes through ``comment_fakes.Canned``; nothing here reaches the network.
"""
from __future__ import annotations

import itertools
import re

import pytest

from scripts.ci.docker_preview import comments
from scripts.ci.docker_preview.comments import Reported, State, Variant
from tests.ci.docker_preview import comment_fakes as fakes
from tests.ci.docker_preview.comment_fakes import (
    DESKTOP_DIGEST,
    DESKTOP_TAG,
    HEAD_SHA,
    LOGIN,
    PR,
    RUN_URL,
    SHA7,
    SLIM_DIGEST,
    SLIM_TAG,
    Canned,
)

IMAGE = "docker.io/nousresearch/hermes-agent"
POST_PATH = f"/repos/NousResearch/hermes-agent/issues/{PR}/comments"
COMMENT_ID = 987
PATCH_PATH = f"/repos/NousResearch/hermes-agent/issues/comments/{COMMENT_ID}"
ACTIVE_RUN_URL = "https://github.com/NousResearch/hermes-agent/actions/runs/4999"
SLIM_REF = f"{IMAGE}:{SLIM_TAG}@{SLIM_DIGEST}"
DESKTOP_REF = f"{IMAGE}:{DESKTOP_TAG}@{DESKTOP_DIGEST}"
OUTCOMES = ("published", "existing", "conflict", "stale-head", "closed", "missing", "error", "not-attempted",
            "unknown", "")
JOBS = ("plan", "build", "publish", "report")

ACK = ("**Preview build started** for commit `1a2b3c4`, requested by `octocat`.\n\n"
       "Building the slim and desktop images. This comment will be updated when the run finishes: "
       f"[workflow run]({RUN_URL})")
SUCCESS = ("**Preview images published** for commit `1a2b3c4`, requested by `octocat`.\n\n"
           f"- slim: `{SLIM_REF}`\n"
           f"- desktop: `{DESKTOP_REF}`\n\n"
           f"[Workflow run]({RUN_URL})")
SUCCESS_EXISTING_SLIM = ("**Preview images published** for commit `1a2b3c4`, requested by `octocat`.\n\n"
                         f"- slim: `{SLIM_REF}` (already published earlier; its platform and labels match this commit)\n"
                         f"- desktop: `{DESKTOP_REF}`\n\n"
                         f"[Workflow run]({RUN_URL})")
CANCELLED = ("**Preview build cancelled** for commit `1a2b3c4`, requested by `octocat`. "
             "No preview images are available from this run.\n\n"
             f"Comment `/preview {HEAD_SHA}` to try again. [Workflow run]({RUN_URL})")
FAILED = ("**Preview build failed** for commit `1a2b3c4`, requested by `octocat`. "
          "No preview images are available from this run.\n\n"
          f"Comment `/preview {HEAD_SHA}` to try again. [Workflow run]({RUN_URL})")
BUSY = ("Preview request from `octocat` ignored: another preview run for this pull request is in progress "
        f"([run]({ACTIVE_RUN_URL})). Comment `/preview {HEAD_SHA}` again after it finishes.")
NOT_STARTED = ("Preview request from `octocat` could not start: the check for other preview runs of this pull "
               f"request did not complete. Nothing was built. Comment `/preview {HEAD_SHA}` to try again. "
               f"([run]({RUN_URL}))")
# The member's comment named no commit in the accepted form, or not the head: the reply names the
# head GitHub reports now, never anything from the comment.
CURRENT_HEAD = "9" * 40
MALFORMED = ("Preview request from `octocat` not started: the comment must be `/preview`, one space and the full "
             "40-character SHA of this pull request's head commit, with nothing else. Nothing was built. "
             f"The head is now `{CURRENT_HEAD}`; once you have reviewed it, comment `/preview {CURRENT_HEAD}` "
             f"to build it. ([run]({RUN_URL}))")
NOT_HEAD = ("Preview request from `octocat` not started: the commit in the comment is not this pull request's "
            "current head. Nothing was built. "
            f"The head is now `{CURRENT_HEAD}`; once you have reviewed it, comment `/preview {CURRENT_HEAD}` "
            f"to build it. ([run]({RUN_URL}))")
REASONS = {
    "conflict": "a different image already has this tag",
    "stale-head": "the pull request's head changed during the run",
    "closed": "the pull request was closed during the run",
    "missing": "the image was removed from the registry during the run",
    "error": "the registry or GitHub returned an error",
    "not-attempted": "the run stopped before publishing it",
    "unknown": "the run stopped before publishing it",
    "": "the run stopped before publishing it",
    "bogus": "the run stopped before publishing it",
}


def half(ok: str, missing: str, reason: str) -> str:
    return ("**Preview only partly published** for commit `1a2b3c4`, requested by `octocat`. "
            "No complete preview is available from this run.\n\n"
            f"- {ok}: published (see the workflow run for the image reference)\n"
            f"- {missing}: not available ({reason})\n\n"
            f"Comment `/preview {HEAD_SHA}` to try again. [Workflow run]({RUN_URL})")


@pytest.fixture(autouse=True)
def _no_unexpected_requests():
    Canned.instances.clear()
    yield
    assert [call for fetch in Canned.instances for call in fetch.unexpected] == []


def variants(slim_outcome="published", desktop_outcome="published", *, slim_tag=SLIM_TAG,
             desktop_tag=DESKTOP_TAG, slim_digest=SLIM_DIGEST, desktop_digest=DESKTOP_DIGEST, pr=PR,
             sha7=SHA7) -> tuple[Variant, Variant]:
    return comments.check_variants(Reported(slim_tag, slim_outcome, slim_digest),
                                   Reported(desktop_tag, desktop_outcome, desktop_digest), pr=pr, sha7=sha7)


def results(cancelled: str | None = None) -> dict:
    return {job: "cancelled" if job == cancelled else "success" for job in JOBS}


def final(slim: Variant, desktop: Variant, jobs: dict | None = None) -> str:
    state = comments.final_state(slim, desktop, jobs or results())
    return comments.render_final(state, slim=slim, desktop=desktop, head=HEAD_SHA, login=LOGIN, run_url=RUN_URL)


# ── CM-valid ─────────────────────────────────────────────────────────────────


def test_login_pattern_is_the_gate_literal():
    assert comments.LOGIN_PATTERN.pattern == r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$"


@pytest.mark.parametrize("login", ["octocat", "a", "a-b", "A1", "1-2-3", "a" * 39, "x" + "-y" * 19])
def test_login_accepted(login):
    assert comments.valid_login(login) is True


@pytest.mark.parametrize("login", ["", "-a", "a-", "a--b", "a@b", "a`b", "a" * 40, "dependabot[bot]", "é",
                                   "octocat\n", "oct cat", "a_b", "a.b", "١٢", "<b>", None, 7])
def test_login_refused(login):
    assert comments.valid_login(login) is False


@pytest.mark.parametrize("value", ["", "0", "-1", "01", "1e3", " 12", "12 ", "+1", "1.0", "١٢", "12\n",
                                   "9007199254740992", "12345678901234567", None])
def test_id_refused(value):
    assert comments.parse_id(value) is None


@pytest.mark.parametrize(("value", "expected"), [("1", 1), ("987", 987), ("9007199254740991", 9007199254740991)])
def test_id_accepted(value, expected):
    assert comments.parse_id(value) == expected


@pytest.mark.parametrize("value", ["", "0", "01", "12345678", "1a", "-1", " 1", None])
def test_pr_refused(value):
    assert comments.parse_pr(value) is None


@pytest.mark.parametrize(("value", "expected"), [("1", 1), ("1234", 1234), ("9999999", 9999999)])
def test_pr_accepted(value, expected):
    assert comments.parse_pr(value) == expected


def test_run_url_is_built_from_constants():
    assert comments.run_url(4999) == ACTIVE_RUN_URL


def test_valid_variants_are_available_with_their_refs():
    slim, desktop = variants("published", "existing")
    assert (slim.available, slim.ref, slim.outcome) == (True, SLIM_REF, "published")
    assert (desktop.available, desktop.ref, desktop.outcome) == (True, DESKTOP_REF, "existing")


@pytest.mark.parametrize("digest", ["", "sha256:" + "A" * 64, "sha256:" + "a" * 63, "sha512:" + "a" * 64,
                                    SLIM_DIGEST + "\n", "sha256:" + "a" * 65, " " + SLIM_DIGEST])
def test_bad_digest_makes_the_variant_unavailable(digest):
    slim, desktop = variants(slim_digest=digest)
    assert slim.available is False and slim.ref is None
    assert desktop.available is True


@pytest.mark.parametrize("tag", [
    f"v0.23.3-pr{PR + 1}-{SHA7}",     # other PR
    f"v0.23.3-pr{PR}-1a2b3c5",        # other commit
    DESKTOP_TAG,                       # slim slot holding the desktop tag
    f"{SLIM_TAG}-amd64",               # single-arch form
    "latest", "", SLIM_TAG + "\n",
])
def test_slim_tag_cross_checks(tag):
    slim, _ = variants(slim_tag=tag, desktop_tag=f"{tag}-desktop")
    assert slim.available is False


@pytest.mark.parametrize("tag", [
    f"v0.23.3-pr{PR + 1}-{SHA7}-desktop",  # other PR
    f"v0.23.3-pr{PR}-1a2b3c5-desktop",     # other commit
    SLIM_TAG,                               # desktop slot holding slim
    f"{SLIM_TAG}-amd64-desktop",            # single-arch form
    f"v0.23.4-pr{PR}-{SHA7}-desktop",       # not the slim tag + "-desktop"
    "latest-desktop", "",
])
def test_desktop_tag_cross_checks(tag):
    slim, desktop = variants(desktop_tag=tag)
    assert slim.available is True
    assert desktop.available is False


def test_outcome_outside_the_enum_reads_unknown():
    slim, desktop = variants("not-attempted", "Published")
    assert (slim.outcome, desktop.outcome) == ("unknown", "unknown")
    assert not slim.available and not desktop.available


# ── CM-golden ────────────────────────────────────────────────────────────────


def test_ack_body():
    assert comments.render_ack(sha7=SHA7, login=LOGIN, run_url=RUN_URL) == ACK


def test_success_body():
    assert final(*variants("published", "published")) == SUCCESS


def test_success_body_notes_an_existing_image():
    assert final(*variants("existing", "published")) == SUCCESS_EXISTING_SLIM
    assert final(*variants("published", "existing")) == SUCCESS.replace(
        f"`{DESKTOP_REF}`\n", f"`{DESKTOP_REF}` (already published earlier; its platform and labels match this commit)\n")


@pytest.mark.parametrize("outcome", list(REASONS))
def test_half_body_slim_only(outcome):
    assert final(*variants("published", outcome)) == half("slim", "desktop", REASONS[outcome])


@pytest.mark.parametrize("outcome", list(REASONS))
def test_half_body_desktop_only(outcome):
    assert final(*variants(outcome, "existing")) == half("desktop", "slim", REASONS[outcome])


def test_half_body_for_an_available_outcome_with_a_bad_digest():
    assert final(*variants("published", "published", desktop_digest="")) == half(
        "slim", "desktop", "the run stopped before publishing it")


def test_cancelled_and_failed_bodies():
    slim, desktop = variants("error", "not-attempted")
    assert final(slim, desktop, results("build")) == CANCELLED
    assert final(slim, desktop) == FAILED


def test_busy_and_not_started_bodies():
    assert comments.render_busy(login=LOGIN, head=HEAD_SHA, active_run_url=ACTIVE_RUN_URL) == BUSY
    assert comments.render_not_started(login=LOGIN, head=HEAD_SHA, run_url=RUN_URL) == NOT_STARTED


def test_refused_bodies_name_the_current_head_ready_to_copy():
    assert comments.render_refused("malformed", login=LOGIN, head=CURRENT_HEAD, run_url=RUN_URL) == MALFORMED
    assert comments.render_refused("not-head", login=LOGIN, head=CURRENT_HEAD, run_url=RUN_URL) == NOT_HEAD


# ── CM-state ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("slim_outcome", "desktop_outcome"), list(itertools.product(OUTCOMES, repeat=2)))
def test_final_state_truth_table(slim_outcome, desktop_outcome):
    slim, desktop = variants(slim_outcome, desktop_outcome)
    available = sum(outcome in ("published", "existing") for outcome in (slim_outcome, desktop_outcome))
    for cancelled in (None, *JOBS):
        if available == 2:
            expected = State.SUCCESS
        elif available == 1:
            expected = State.HALF
        else:
            expected = State.FAILED if cancelled is None else State.CANCELLED
        assert comments.final_state(slim, desktop, results(cancelled)) is expected, cancelled


def test_final_state_with_bad_digests_is_not_success():
    assert comments.final_state(*variants(slim_digest="sha256:x"), results()) is State.HALF
    assert comments.final_state(*variants(slim_digest="", desktop_digest=""), results()) is State.FAILED


# ── CM-safe ──────────────────────────────────────────────────────────────────

LONG_LOGIN = "a" * 39
LONG_PR = 9_999_999
LONG_HEAD = "abcdef1" + "9" * 33
LONG_SHA7 = LONG_HEAD[:7]
LONG_SLIM = f"v999.999999999.999999999-pr{LONG_PR}-{LONG_SHA7}"
LONG_RUN_URL = "https://github.com/NousResearch/hermes-agent/actions/runs/9007199254740991"
RUN_LINK = re.compile(r"\]\(https://github\.com/NousResearch/hermes-agent/actions/runs/[1-9][0-9]{0,15}\)")


def all_bodies(login=LONG_LOGIN):
    bodies = {"ack": comments.render_ack(sha7=LONG_SHA7, login=login, run_url=LONG_RUN_URL),
              "busy": comments.render_busy(login=login, head=LONG_HEAD, active_run_url=LONG_RUN_URL),
              "not-started": comments.render_not_started(login=login, head=LONG_HEAD, run_url=LONG_RUN_URL),
              **{f"refused:{kind}": comments.render_refused(kind, login=login, head=LONG_HEAD, run_url=LONG_RUN_URL)
                 for kind in ("malformed", "not-head")}}
    for slim_outcome, desktop_outcome in itertools.product(OUTCOMES, repeat=2):
        for cancelled in (None, "publish"):
            slim, desktop = variants(slim_outcome, desktop_outcome, slim_tag=LONG_SLIM,
                                     desktop_tag=f"{LONG_SLIM}-desktop", pr=LONG_PR, sha7=LONG_SHA7)
            state = comments.final_state(slim, desktop, results(cancelled))
            body = comments.render_final(state, slim=slim, desktop=desktop, head=LONG_HEAD, login=login,
                                         run_url=LONG_RUN_URL)
            bodies[f"{state.value}:{slim_outcome}:{desktop_outcome}:{cancelled}"] = body
    return bodies


def test_every_body_is_at_most_1000_characters():
    bodies = all_bodies()
    assert any(key.startswith("success:") for key in bodies)
    for key, body in bodies.items():
        assert 0 < len(body) <= 1000, key


def test_every_at_sign_is_a_digest_separator_inside_a_code_span():
    for key, body in all_bodies().items():
        for index, char in enumerate(body):
            if char == "@":
                assert body[index + 1:index + 8] == "sha256:", key
                assert body[:index].count("`") % 2 == 1, key
        assert f"@{LONG_LOGIN}" not in body and f"`{LONG_LOGIN}`" in body, key


def test_no_html_and_only_run_links():
    for key, body in all_bodies().items():
        assert "<" not in body, key
        assert body.count("](") == len(RUN_LINK.findall(body)) == 1, key


def test_image_refs_and_digests_only_in_success_bodies():
    for key, body in all_bodies().items():
        if key.startswith("success:"):
            assert IMAGE in body and "sha256:" in body, key
        else:
            assert IMAGE not in body and "sha256:" not in body and LONG_SLIM not in body, key


# ── CM-ack ───────────────────────────────────────────────────────────────────


def ack_fetch(answer=None) -> Canned:
    return Canned({("POST", POST_PATH): answer or (201, {"id": COMMENT_ID})})


def test_ack_posts_one_comment_and_outputs_its_id(tmp_path, capsys):
    env = fakes.base_env(tmp_path)
    fetch = ack_fetch()
    assert comments.main_ack(env, fetch) == 0
    assert fetch.calls == [("POST", POST_PATH, {"body": ACK})]
    assert fakes.outputs(env) == {"comment-id": str(COMMENT_ID)}
    assert "::warning" not in capsys.readouterr().out
    assert fakes.summary(env) == ""


@pytest.mark.parametrize("attempt", ["2", "", "01", None])
def test_ack_refuses_a_rerun_before_any_request(tmp_path, capsys, attempt):
    env = fakes.base_env(tmp_path, GITHUB_RUN_ATTEMPT=attempt)
    fetch = ack_fetch()
    assert comments.main_ack(env, fetch) == 1
    assert fetch.calls == []
    assert fakes.outputs(env) == {}
    assert "re-runs post nothing; comment /preview with the full head SHA again" in capsys.readouterr().out


INVALID_INPUTS = [
    ("GITHUB_REPOSITORY", "someone/hermes-agent"), ("GITHUB_REPOSITORY", None),
    ("PR", "0"), ("PR", "01"), ("PR", "12345678"), ("PR", "1a"), ("PR", None),
    ("REQUESTER_LOGIN", "a--b"), ("REQUESTER_LOGIN", "dependabot[bot]"), ("REQUESTER_LOGIN", ""),
    ("REQUESTER_LOGIN", None),
    ("GITHUB_RUN_ID", "0"), ("GITHUB_RUN_ID", "x"), ("GITHUB_RUN_ID", "9007199254740992"), ("GITHUB_RUN_ID", None),
]
INVALID_HEAD = [("HEAD_SHA", "1A2B3C4" + "d" * 33), ("HEAD_SHA", "1a2b3c4"), ("HEAD_SHA", "1a2b3c4" + "d" * 34),
                ("HEAD_SHA", ""), ("HEAD_SHA", None)]


@pytest.mark.parametrize(("name", "value"), INVALID_INPUTS + INVALID_HEAD)
def test_ack_refuses_invalid_input_before_any_request(tmp_path, name, value):
    env = fakes.base_env(tmp_path, **{name: value})
    fetch = ack_fetch()
    assert comments.main_ack(env, fetch) == 1
    assert fetch.calls == []
    assert fakes.outputs(env) == {}


@pytest.mark.parametrize("answer", [
    (201, {"id": 0}), (201, {"id": "987"}), (201, {"id": True}), (201, {}), (201, None), (201, {"id": -1}),
    (201, {"id": 9007199254740992}), (201, {"id": 98.7}), (201, [COMMENT_ID]),
])
def test_ack_without_a_valid_comment_id_warns(tmp_path, capsys, answer):
    env = fakes.base_env(tmp_path)
    fetch = ack_fetch(answer)
    assert comments.main_ack(env, fetch) == 0
    assert len(fetch.calls) == 1
    assert fakes.outputs(env) == {}
    out = capsys.readouterr().out
    line = "::warning title=Preview comment::the acknowledgement comment could not be posted"
    assert line in out and line in fakes.summary(env)


@pytest.mark.parametrize("answer", [(403, None), (404, None), (410, None), (422, None), (500, None), (502, None),
                                    (200, {"id": COMMENT_ID}), TimeoutError("timed out"), OSError("reset")])
def test_ack_api_failure_warns_and_exits_zero(tmp_path, capsys, answer):
    env = fakes.base_env(tmp_path)
    fetch = ack_fetch(answer)
    assert comments.main_ack(env, fetch) == 0
    assert len(fetch.calls) == 1
    assert fakes.outputs(env) == {}
    out = capsys.readouterr().out
    line = "::warning title=Preview comment::the acknowledgement comment could not be posted ("
    assert line in out and line in fakes.summary(env)
    if isinstance(answer, tuple):
        assert f"(HTTP {answer[0]}" in out


# ── CM-notify ────────────────────────────────────────────────────────────────


def notify_env(tmp_path, **overrides):
    values = {"AUTH_RESULT": "success", "ADMIT_RESULT": "failure", "DECISION": "busy", "ACTIVE_RUN_ID": "4999",
              "REFUSAL": "", "CURRENT_HEAD": ""}
    values.update(overrides)
    return fakes.base_env(tmp_path, **values)


def notify_fetch(answer=None) -> Canned:
    return Canned({("POST", POST_PATH): answer or (201, {"id": 1})})


def test_notify_busy_links_the_active_run(tmp_path, capsys):
    env = notify_env(tmp_path)
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 0
    assert fetch.calls == [("POST", POST_PATH, {"body": BUSY})]
    assert "::warning" not in capsys.readouterr().out


@pytest.mark.parametrize("result", ["failure", "cancelled"])
@pytest.mark.parametrize(("decision", "active"), [
    ("busy", ""), ("busy", "0"), ("busy", "x"), ("busy", "9007199254740992"), ("busy", None),
    ("unavailable", ""), ("unavailable", "4999"), ("", ""), (None, None), ("proceed", "4999"),
])
def test_notify_not_started(tmp_path, result, decision, active):
    env = notify_env(tmp_path, ADMIT_RESULT=result, DECISION=decision, ACTIVE_RUN_ID=active)
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 0
    assert fetch.calls == [("POST", POST_PATH, {"body": NOT_STARTED})]


@pytest.mark.parametrize("attempt", ["2", "", None])
def test_notify_refuses_a_rerun_before_any_request(tmp_path, capsys, attempt):
    env = notify_env(tmp_path, GITHUB_RUN_ATTEMPT=attempt)
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 1
    assert fetch.calls == []
    assert "re-runs post nothing; comment /preview with the full head SHA again" in capsys.readouterr().out


@pytest.mark.parametrize("result", ["success", "skipped", "", "failed", None])
def test_notify_refuses_when_admit_did_not_fail(tmp_path, result):
    env = notify_env(tmp_path, ADMIT_RESULT=result)
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 1
    assert fetch.calls == []


@pytest.mark.parametrize(("name", "value"), INVALID_INPUTS)
def test_notify_refuses_invalid_input_before_any_request(tmp_path, name, value):
    env = notify_env(tmp_path, **{name: value})
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 1
    assert fetch.calls == []


@pytest.mark.parametrize(("name", "value"), INVALID_HEAD)
def test_notify_refuses_an_invalid_head_before_any_request(tmp_path, name, value):
    env = notify_env(tmp_path, **{name: value})
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 1
    assert fetch.calls == []


def refused_env(tmp_path, **overrides):
    # auth failed after resolve-pr named the head; auth's own head-sha is empty then.
    values = {"AUTH_RESULT": "failure", "ADMIT_RESULT": "skipped", "DECISION": "", "ACTIVE_RUN_ID": "",
              "HEAD_SHA": "", "REFUSAL": "malformed", "CURRENT_HEAD": CURRENT_HEAD}
    values.update(overrides)
    return fakes.base_env(tmp_path, **values)


@pytest.mark.parametrize(("refusal", "body"), [("malformed", MALFORMED), ("not-head", NOT_HEAD)])
def test_notify_tells_a_refused_member_the_current_head(tmp_path, capsys, refusal, body):
    env = refused_env(tmp_path, REFUSAL=refusal)
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 0
    assert fetch.calls == [("POST", POST_PATH, {"body": body})]
    assert "::warning" not in capsys.readouterr().out


@pytest.mark.parametrize(("name", "value"), [
    ("REFUSAL", ""), ("REFUSAL", None), ("REFUSAL", "bogus"), ("REFUSAL", "Malformed"), ("REFUSAL", "not-head\n"),
    ("CURRENT_HEAD", ""), ("CURRENT_HEAD", None), ("CURRENT_HEAD", CURRENT_HEAD.upper().replace("9", "A")),
    ("CURRENT_HEAD", CURRENT_HEAD[:7]), ("CURRENT_HEAD", CURRENT_HEAD + "\n"), ("CURRENT_HEAD", CURRENT_HEAD + "9"),
    *INVALID_INPUTS,
])
def test_notify_refuses_an_invalid_refusal_before_any_request(tmp_path, name, value):
    env = refused_env(tmp_path, **{name: value})
    fetch = notify_fetch()
    assert comments.main_notify(env, fetch) == 1
    assert fetch.calls == []


@pytest.mark.parametrize("auth", ["cancelled", "skipped", "", None])
def test_notify_refuses_unless_auth_succeeded_or_refused(tmp_path, auth):
    for env in (notify_env(tmp_path, AUTH_RESULT=auth), refused_env(tmp_path, AUTH_RESULT=auth)):
        fetch = notify_fetch()
        assert comments.main_notify(env, fetch) == 1
        assert fetch.calls == []


@pytest.mark.parametrize("answer", [(403, None), (500, None), (200, {}), OSError("reset")])
def test_notify_api_failure_warns_and_exits_zero(tmp_path, capsys, answer):
    env = notify_env(tmp_path)
    fetch = notify_fetch(answer)
    assert comments.main_notify(env, fetch) == 0
    assert len(fetch.calls) == 1
    out = capsys.readouterr().out
    line = "::warning title=Preview comment::the preview reply could not be posted ("
    assert line in out and line in fakes.summary(env)


# ── CM-finish ────────────────────────────────────────────────────────────────


def finish_env(tmp_path, **overrides):
    values = {"COMMENT_ID": str(COMMENT_ID), "SLIM_TAG": SLIM_TAG, "DESKTOP_TAG": DESKTOP_TAG,
              "SLIM_OUTCOME": "published", "SLIM_DIGEST": SLIM_DIGEST, "DESKTOP_OUTCOME": "published",
              "DESKTOP_DIGEST": DESKTOP_DIGEST, "PLAN_RESULT": "success", "BUILD_RESULT": "success",
              "PUBLISH_RESULT": "success", "REPORT_RESULT": "success"}
    values.update(overrides)
    return fakes.base_env(tmp_path, **values)


def finish_fetch(answer=None) -> Canned:
    return Canned({("PATCH", PATCH_PATH): answer or (200, {"id": COMMENT_ID})})


@pytest.mark.parametrize(("overrides", "body"), [
    ({}, SUCCESS),
    ({"SLIM_OUTCOME": "existing"}, SUCCESS_EXISTING_SLIM),
    ({"DESKTOP_OUTCOME": "conflict", "DESKTOP_DIGEST": ""}, half("slim", "desktop", REASONS["conflict"])),
    ({"SLIM_OUTCOME": "stale-head", "SLIM_DIGEST": ""}, half("desktop", "slim", REASONS["stale-head"])),
    ({"SLIM_OUTCOME": "error", "DESKTOP_OUTCOME": "closed", "PUBLISH_RESULT": "success"}, FAILED),
    ({"SLIM_OUTCOME": "", "DESKTOP_OUTCOME": "", "SLIM_DIGEST": "", "DESKTOP_DIGEST": "",
      "BUILD_RESULT": "cancelled", "PUBLISH_RESULT": "skipped"}, CANCELLED),
    ({"SLIM_OUTCOME": "", "DESKTOP_OUTCOME": "", "SLIM_DIGEST": "", "DESKTOP_DIGEST": "",
      "REPORT_RESULT": "cancelled"}, CANCELLED),
])
def test_finish_edits_the_ack_by_id(tmp_path, capsys, overrides, body):
    env = finish_env(tmp_path, **overrides)
    fetch = finish_fetch()
    assert comments.main_finish(env, fetch) == 0
    assert fetch.calls == [("PATCH", PATCH_PATH, {"body": body})]
    assert "::warning" not in capsys.readouterr().out
    assert fakes.summary(env) == ""


@pytest.mark.parametrize(("plan", "body"), [("failure", FAILED), ("cancelled", CANCELLED)])
def test_finish_after_plan_failed_has_no_tags(tmp_path, plan, body):
    env = finish_env(tmp_path, SLIM_TAG="", DESKTOP_TAG="", SLIM_OUTCOME="", SLIM_DIGEST="", DESKTOP_OUTCOME="",
                     DESKTOP_DIGEST="", PLAN_RESULT=plan, BUILD_RESULT="skipped", PUBLISH_RESULT="skipped")
    fetch = finish_fetch()
    assert comments.main_finish(env, fetch) == 0
    assert fetch.calls == [("PATCH", PATCH_PATH, {"body": body})]


def test_finish_with_published_outcomes_but_mismatched_tags_advertises_nothing(tmp_path):
    env = finish_env(tmp_path, SLIM_TAG=f"v0.23.3-pr{PR + 1}-{SHA7}", DESKTOP_TAG=f"v0.23.3-pr{PR + 1}-{SHA7}-desktop")
    fetch = finish_fetch()
    assert comments.main_finish(env, fetch) == 0
    assert [(method, path) for method, path, _ in fetch.calls] == [("PATCH", PATCH_PATH)]
    body = (fetch.calls[0][2] or {})["body"]
    assert body.startswith("**Preview build failed**") and "sha256:" not in body


@pytest.mark.parametrize("attempt", ["2", "", None])
def test_finish_refuses_a_rerun_before_any_request(tmp_path, capsys, attempt):
    env = finish_env(tmp_path, GITHUB_RUN_ATTEMPT=attempt)
    fetch = finish_fetch()
    assert comments.main_finish(env, fetch) == 1
    assert fetch.calls == []
    assert "re-runs post nothing; comment /preview with the full head SHA again" in capsys.readouterr().out


@pytest.mark.parametrize("comment_id", ["", "0", "-1", "01", "1e3", " 12", "9007199254740992", "abc", "12\n", None])
def test_finish_refuses_an_invalid_comment_id(tmp_path, comment_id):
    env = finish_env(tmp_path, COMMENT_ID=comment_id)
    fetch = finish_fetch()
    assert comments.main_finish(env, fetch) == 1
    assert fetch.calls == []


@pytest.mark.parametrize(("name", "value"), INVALID_INPUTS + INVALID_HEAD)
def test_finish_refuses_invalid_input_before_any_request(tmp_path, name, value):
    env = finish_env(tmp_path, **{name: value})
    fetch = finish_fetch()
    assert comments.main_finish(env, fetch) == 1
    assert fetch.calls == []


@pytest.mark.parametrize("answer", [(404, None), (403, None), (410, None), (422, None), (500, None),
                                    (201, {"id": COMMENT_ID}), TimeoutError("timed out")])
def test_finish_api_failure_warns_and_exits_zero(tmp_path, capsys, answer):
    env = finish_env(tmp_path)
    fetch = finish_fetch(answer)
    assert comments.main_finish(env, fetch) == 0
    assert [(method, path) for method, path, _ in fetch.calls] == [("PATCH", PATCH_PATH)]
    out = capsys.readouterr().out
    line = f"::warning title=Preview comment::the PR comment {COMMENT_ID} could not be updated ("
    assert line in out and line in fakes.summary(env)
    if isinstance(answer, tuple):
        assert f"(HTTP {answer[0]})" in out


# ── no API text in any log or summary ────────────────────────────────────────

MARKER = "FORGED-MARKER"
FORGED_BODY = {"message": f"\n::notice::{MARKER}", "documentation_url": f"\n::error::{MARKER}"}


@pytest.mark.parametrize(("main", "env_of", "route"), [
    (comments.main_ack, fakes.base_env, ("POST", POST_PATH)),
    (comments.main_notify, notify_env, ("POST", POST_PATH)),
    (comments.main_finish, finish_env, ("PATCH", PATCH_PATH)),
])
def test_error_body_is_never_printed(tmp_path, capsys, main, env_of, route):
    env = env_of(tmp_path)
    fetch = Canned({route: (422, FORGED_BODY)})
    assert main(env, fetch) == 0
    streams = capsys.readouterr()
    text = streams.out + streams.err + fakes.summary(env) + open(env["GITHUB_OUTPUT"], encoding="utf-8").read()
    assert MARKER not in text
    assert "(HTTP 422)" in streams.out
