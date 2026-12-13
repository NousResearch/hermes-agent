"""PR comments of a preview run: the acknowledgement, its final edit, and the one-off reply to a
request that was ignored, could not start, or named no commit that is the PR's head.

Bodies interpolate only validated values: the requester login (GitHub login grammar), the head
commit (a 40-hex SHA, in full in the command to retry with), run URLs built from constants and a
numeric run id, and preview image refs whose tag and digest are re-checked here against the PR
and commit. Nothing PR-authored (title, body, branch names, comment text) and no API response
text is ever used.

``main_ack``, ``main_notify`` and ``main_finish`` make at most one request each through the
injected ``Fetch``, never retried. A refusal (a re-run, or an input that fails validation) makes
no request and exits 1; an API failure is a warning and exits 0, so a comment never decides the
run's conclusion.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from scripts.ci.docker_preview import registry, tags
from scripts.ci.docker_preview.github import Fetch

REPOSITORY = "NousResearch/hermes-agent"
RUN_URL_PREFIX = f"https://github.com/{REPOSITORY}/actions/runs/"
IMAGE = registry.IMAGE
# The same literal as the gate's: a GitHub login, which cannot open Markdown, HTML or a mention.
LOGIN_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
# Run and comment ids travel as JSON numbers; beyond 2^53 - 1 they are not exact.
MAX_JSON_INT = 2**53 - 1
_ID = re.compile(r"[1-9][0-9]{0,15}")
_PR = re.compile(r"[1-9][0-9]{0,6}")
_HEAD_SHA = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_DESKTOP_SUFFIX = "-desktop"

RERUN_MESSAGE = "re-runs post nothing; comment /preview with the full head SHA again"
# Outcomes ``publish`` reports per variant; anything else reads as "unknown".
OUTCOMES = frozenset({"published", "existing", "conflict", "stale-head", "closed", "missing", "error"})
AVAILABLE = frozenset({"published", "existing"})
REASONS = {
    "conflict": "a different image already has this tag",
    "stale-head": "the pull request's head changed during the run",
    "closed": "the pull request was closed during the run",
    "missing": "the image was removed from the registry during the run",
    "error": "the registry or GitHub returned an error",
}
DEFAULT_REASON = "the run stopped before publishing it"
# resolve-pr's refusals of a member's command: why it bound no commit.
REFUSALS = {
    "malformed": "the comment must be `/preview`, one space and the full 40-character SHA of this pull request's "
                 "head commit, with nothing else",
    "not-head": "the commit in the comment is not this pull request's current head",
}
# "existing" may be a metadata match (publish's detail says which): never claim the same bytes.
EXISTING_NOTE = " (already published earlier; its platform and labels match this commit)"
RESULT_JOBS = ("plan", "build", "publish", "report")


class State(Enum):
    SUCCESS = "success"
    HALF = "half"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class Reported:
    """One variant as ``plan`` and ``publish`` reported it; nothing here is validated yet."""

    tag: str
    outcome: str
    digest: str


@dataclass(frozen=True)
class Variant:
    """One variant after validation: ``ref`` is set only when it may be advertised."""

    name: str
    outcome: str
    ref: str | None = None

    @property
    def available(self) -> bool:
        return self.ref is not None


class _Refused(Exception):
    """An input broke the job contract: no request is made and the step exits 1."""


@dataclass(frozen=True)
class _Request:
    pr: int
    login: str
    run_id: int
    head: str

    @property
    def sha7(self) -> str:
        return self.head[:7]


def valid_login(value: object) -> bool:
    return isinstance(value, str) and LOGIN_PATTERN.fullmatch(value) is not None


def parse_id(value: object) -> int | None:
    """A run or comment id: decimal ASCII digits, no sign or leading zero, at most 2^53 - 1."""
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        return None
    number = int(value)
    return number if number <= MAX_JSON_INT else None


def parse_pr(value: object) -> int | None:
    if not isinstance(value, str) or _PR.fullmatch(value) is None:
        return None
    return int(value)


def run_url(run_id: int) -> str:
    return f"{RUN_URL_PREFIX}{run_id}"


def _tag_of(tag: str, *, pr: int, sha7: str, desktop: bool) -> bool:
    try:
        parsed = tags.require_preview(tag)
    except tags.PreviewTagError:
        return False
    return parsed.pr == pr and parsed.commit == sha7 and parsed.arch is None and parsed.desktop is desktop


def check_variants(slim: Reported, desktop: Reported, *, pr: int, sha7: str) -> tuple[Variant, Variant]:
    """Both variants with the outcome normalised and the full ref only when the outcome is
    available, the digest well-formed and the tag this PR's and commit's (desktop = slim tag +
    ``-desktop``)."""
    tag_ok = {
        "slim": _tag_of(slim.tag, pr=pr, sha7=sha7, desktop=False),
        "desktop": _tag_of(desktop.tag, pr=pr, sha7=sha7, desktop=True)
        and desktop.tag == slim.tag + _DESKTOP_SUFFIX,
    }
    checked = []
    for name, reported in (("slim", slim), ("desktop", desktop)):
        outcome = reported.outcome if reported.outcome in OUTCOMES else "unknown"
        ok = outcome in AVAILABLE and tag_ok[name] and _DIGEST.fullmatch(reported.digest) is not None
        checked.append(Variant(name, outcome, f"{IMAGE}:{reported.tag}@{reported.digest}" if ok else None))
    return checked[0], checked[1]


def final_state(slim: Variant, desktop: Variant, results: Mapping[str, str]) -> State:
    available = slim.available + desktop.available
    if available == 2:
        return State.SUCCESS
    if available == 1:
        return State.HALF
    if any(results.get(job) == "cancelled" for job in RESULT_JOBS):
        return State.CANCELLED
    return State.FAILED


def render_ack(*, sha7: str, login: str, run_url: str) -> str:
    return (f"**Preview build started** for commit `{sha7}`, requested by `{login}`.\n\n"
            "Building the slim and desktop images. This comment will be updated when the run finishes: "
            f"[workflow run]({run_url})")


def _available_line(variant: Variant) -> str:
    note = EXISTING_NOTE if variant.outcome == "existing" else ""
    return f"- {variant.name}: `{variant.ref}`{note}"


def _command(head: str) -> str:
    return f"`/preview {head}`"


def render_final(state: State, *, slim: Variant, desktop: Variant, head: str, login: str, run_url: str) -> str:
    who = f"for commit `{head[:7]}`, requested by `{login}`."
    if state is State.SUCCESS:
        return (f"**Preview images published** {who}\n\n"
                f"{_available_line(slim)}\n{_available_line(desktop)}\n\n"
                f"[Workflow run]({run_url})")
    retry = f"Comment {_command(head)} to try again. [Workflow run]({run_url})"
    if state is State.HALF:
        ok, missing = (slim, desktop) if slim.available else (desktop, slim)
        reason = REASONS.get(missing.outcome, DEFAULT_REASON)
        return (f"**Preview only partly published** {who} No complete preview is available from this run.\n\n"
                f"- {ok.name}: published (see the workflow run for the image reference)\n"
                f"- {missing.name}: not available ({reason})\n\n"
                f"{retry}")
    title = "Preview build cancelled" if state is State.CANCELLED else "Preview build failed"
    return f"**{title}** {who} No preview images are available from this run.\n\n{retry}"


def render_busy(*, login: str, head: str, active_run_url: str) -> str:
    return (f"Preview request from `{login}` ignored: another preview run for this pull request is in progress "
            f"([run]({active_run_url})). Comment {_command(head)} again after it finishes.")


def render_not_started(*, login: str, head: str, run_url: str) -> str:
    return (f"Preview request from `{login}` could not start: the check for other preview runs of this pull "
            f"request did not complete. Nothing was built. Comment {_command(head)} to try again. "
            f"([run]({run_url}))")


def render_refused(refusal: str, *, login: str, head: str, run_url: str) -> str:
    """The reply to a member whose command bound no commit: why, and the command for the head now."""
    return (f"Preview request from `{login}` not started: {REFUSALS[refusal]}. Nothing was built. "
            f"The head is now `{head}`; once you have reviewed it, comment {_command(head)} to build it. "
            f"([run]({run_url}))")


def append_to(env: Mapping[str, str], name: str, text: str) -> None:
    """Append ``text`` to the runner file named by ``env[name]`` (``GITHUB_OUTPUT``,
    ``GITHUB_STEP_SUMMARY``)."""
    with open(env[name], "a", encoding="utf-8") as handle:
        handle.write(text)


def refuse(message: str, title: str = "Preview comment refused") -> int:
    print(f"::error title={title}::{message}")
    return 1


def _warn(env: Mapping[str, str], message: str) -> None:
    line = f"::warning title=Preview comment::{message}"
    print(line)
    append_to(env, "GITHUB_STEP_SUMMARY", line + "\n")


def _request(env: Mapping[str, str]) -> _Request:
    """The inputs every comment job shares, each validated; values are never echoed."""
    if env.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise _Refused(f"GITHUB_REPOSITORY is not {REPOSITORY}")
    pr = parse_pr(env.get("PR"))
    if pr is None:
        raise _Refused("PR is not a pull request number")
    login = env.get("REQUESTER_LOGIN")
    if not valid_login(login):
        raise _Refused("REQUESTER_LOGIN is not a GitHub login")
    run_id = parse_id(env.get("GITHUB_RUN_ID"))
    if run_id is None:
        raise _Refused("GITHUB_RUN_ID is not a run id")
    return _Request(pr=pr, login=str(login), run_id=run_id, head="")


def _with_head(env: Mapping[str, str], request: _Request, name: str = "HEAD_SHA") -> _Request:
    head = env.get(name)
    if not isinstance(head, str) or _HEAD_SHA.fullmatch(head) is None:
        raise _Refused(f"{name} is not a 40-hex commit SHA")
    return _Request(pr=request.pr, login=request.login, run_id=request.run_id, head=head)


def _send(fetch: Fetch, method: str, path: str, body: str) -> tuple[int | None, object, str]:
    """One request, never retried: ``(status, json, cause)``, status ``None`` when no answer came."""
    try:
        status, data = fetch(method, path, {"body": body})
    except Exception as error:  # health: allow BLE001 -- any transport failure means "not done": a warning, never a retry; no traceback, its text may carry API strings
        return None, None, f"no HTTP answer: {type(error).__name__}"
    return status, data, f"HTTP {status}"


def _json_id(data: object) -> int | None:
    value = data.get("id") if isinstance(data, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_JSON_INT:
        return None
    return value


def main_ack(env: Mapping[str, str], fetch: Fetch) -> int:
    """Post the acknowledgement once and output its id as ``comment-id``."""
    if env.get("GITHUB_RUN_ATTEMPT") != "1":
        return refuse(RERUN_MESSAGE)
    try:
        request = _with_head(env, _request(env))
    except _Refused as error:
        return refuse(str(error))
    body = render_ack(sha7=request.sha7, login=request.login, run_url=run_url(request.run_id))
    status, data, cause = _send(fetch, "POST", f"/repos/{REPOSITORY}/issues/{request.pr}/comments", body)
    comment_id = _json_id(data) if status == 201 else None
    if comment_id is None:
        if status == 201:
            cause += ", no valid comment id"
        _warn(env, f"the acknowledgement comment could not be posted ({cause})")
        return 0
    append_to(env, "GITHUB_OUTPUT", f"comment-id={comment_id}\n")
    return 0


def _notify_body(env: Mapping[str, str]) -> tuple[_Request, str]:
    """The reply ``notify`` posts, from validated inputs only; ``_Refused`` when they break the
    contract: ``auth`` succeeded and ``admit`` failed or was cancelled, or ``auth`` failed with a
    refusal ``resolve-pr`` wrote (after membership passed) and the head it read."""
    auth = env.get("AUTH_RESULT")
    if auth == "failure":
        refusal = env.get("REFUSAL")
        if refusal not in REFUSALS:
            raise _Refused("REFUSAL is not a refusal resolve-pr writes")
        request = _with_head(env, _request(env), "CURRENT_HEAD")
        return request, render_refused(str(refusal), login=request.login, head=request.head,
                                       run_url=run_url(request.run_id))
    if auth != "success":
        raise _Refused("notify runs only after auth succeeded or refused the command")
    if env.get("ADMIT_RESULT") not in ("failure", "cancelled"):
        raise _Refused("notify runs only after admit failed or was cancelled")
    request = _with_head(env, _request(env))
    active = parse_id(env.get("ACTIVE_RUN_ID"))
    if env.get("DECISION") == "busy" and active is not None:
        return request, render_busy(login=request.login, head=request.head, active_run_url=run_url(active))
    return request, render_not_started(login=request.login, head=request.head, run_url=run_url(request.run_id))


def main_notify(env: Mapping[str, str], fetch: Fetch) -> int:
    """Reply once to a member's request that did not start: the active run's link when ``admit``
    decided "busy" with a valid id, "could not start" when it failed otherwise, and the PR's head
    with the command for it when the comment named no commit that is that head."""
    if env.get("GITHUB_RUN_ATTEMPT") != "1":
        return refuse(RERUN_MESSAGE)
    try:
        request, body = _notify_body(env)
    except _Refused as error:
        return refuse(str(error))
    status, _, cause = _send(fetch, "POST", f"/repos/{REPOSITORY}/issues/{request.pr}/comments", body)
    if status != 201:
        _warn(env, f"the preview reply could not be posted ({cause})")
    return 0


def main_finish(env: Mapping[str, str], fetch: Fetch) -> int:
    """Edit this run's acknowledgement (``COMMENT_ID`` from ``ack``) to the run's end state."""
    if env.get("GITHUB_RUN_ATTEMPT") != "1":
        return refuse(RERUN_MESSAGE)
    comment_id = parse_id(env.get("COMMENT_ID"))
    if comment_id is None:
        return refuse("COMMENT_ID is not a comment id")
    try:
        request = _with_head(env, _request(env))
    except _Refused as error:
        return refuse(str(error))
    slim, desktop = check_variants(
        Reported(env.get("SLIM_TAG", ""), env.get("SLIM_OUTCOME", ""), env.get("SLIM_DIGEST", "")),
        Reported(env.get("DESKTOP_TAG", ""), env.get("DESKTOP_OUTCOME", ""), env.get("DESKTOP_DIGEST", "")),
        pr=request.pr, sha7=request.sha7)
    results = {job: env.get(f"{job.upper()}_RESULT", "") for job in RESULT_JOBS}
    state = final_state(slim, desktop, results)
    body = render_final(state, slim=slim, desktop=desktop, head=request.head, login=request.login,
                        run_url=run_url(request.run_id))
    status, _, cause = _send(fetch, "PATCH", f"/repos/{REPOSITORY}/issues/comments/{comment_id}", body)
    if status != 200:
        _warn(env, f"the PR comment {comment_id} could not be updated ({cause})")
    return 0
