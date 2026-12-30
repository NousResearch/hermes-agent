"""The ``auth/gate`` step: is this event a ``/preview`` request the workflow may act on, and which
commit does it name?

Reads only GitHub's event payload and run variables; makes no network request. Every condition
refuses on its own. A refusal of something that is not a request at all (another event or
action, another repository, an issue, a comment that does not start with ``/preview``) is
``ignored``; a request this run must not act on (a re-run, a bot, a malformed author) is
``denied``.

Only the whole body ``/preview <40 lowercase hex>``, optionally followed by ASCII spaces, tabs or
line breaks, binds a commit (``commit``): the commit the
member reviewed, which ``resolve-pr`` requires to be the PR's head. Uppercase hex is not
normalized: GitHub's copy button gives lowercase, and one canonical form keeps the comparison a
plain string equality. Any other body that is ``/preview`` or starts with ``/preview `` is still a
request, with no commit; ``resolve-pr`` refuses it after the membership check, so only a member
is told the accepted form. The comment text is never echoed.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from scripts.ci.docker_preview import actions

REPOSITORY = "NousResearch/hermes-agent"
COMMAND = "/preview"
TRAILING_WHITESPACE = " \t\r\n"
# The one form that binds a commit, matched against the whole body: no flags, so no case folding,
# and [0-9a-f] is ASCII only (\d would admit other scripts' digits).
BOUND_COMMAND = re.compile(r"/preview ([0-9a-f]{40})")
RETRY = "comment /preview with the full head SHA again"
# GitHub's login grammar: ASCII letters and digits, single inner hyphens, at most 39 characters.
LOGIN_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
MAX_PR = 9_999_999


@dataclass(frozen=True)
class Request:
    pr: int
    comment_id: int
    login: str
    user_id: int
    # The commit named in the exact form, else None.
    commit: str | None


class Refused(Exception):
    """The event is not an admissible request. ``kind`` is ``ignored`` (not a request at all) or
    ``denied`` (a request this run must not act on)."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def positive_int(value: object, maximum: int = 2**53 - 1) -> bool:
    """An int (never a bool) from 1 to ``maximum``."""
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= maximum


def as_object(value: object) -> dict:
    """``value`` when it is a JSON object, else an empty one."""
    return value if isinstance(value, dict) else {}


def check(*, event_name: str, event: object, repository: str, run_attempt: str) -> Request:
    """The request in ``event``, or ``Refused``."""
    if event_name != "issue_comment":
        raise Refused("ignored", "not an issue comment event")
    event = as_object(event)
    if event.get("action") != "created":
        raise Refused("ignored", "not a newly created comment")
    if as_object(event.get("repository")).get("full_name") != REPOSITORY or repository != REPOSITORY:
        raise Refused("ignored", f"not a comment in {REPOSITORY}")
    issue = as_object(event.get("issue"))
    if not isinstance(issue.get("pull_request"), dict):
        raise Refused("ignored", "not a pull request comment")
    if not positive_int(issue.get("number"), MAX_PR):
        raise Refused("ignored", "the pull request number is not valid")
    comment = as_object(event.get("comment"))
    body = comment.get("body")
    # Case-sensitive and nothing trimmed here: a space or line break before the command refuses.
    if not isinstance(body, str) or not (body == COMMAND or body.startswith(f"{COMMAND} ")):
        raise Refused("ignored", f"the comment does not start with {COMMAND}")
    # GitHub stores a comment as typed, so one posted with Enter ends in a line break; trailing
    # ASCII space, tab, CR and LF are trimmed before matching. Nothing else is: not before or
    # inside the command, and not Unicode spaces.
    bound = BOUND_COMMAND.fullmatch(body.rstrip(TRAILING_WHITESPACE))
    if run_attempt != "1":
        raise Refused("denied", f"re-runs are refused; {RETRY}")
    user = as_object(comment.get("user"))
    if user.get("type") != "User":
        raise Refused("denied", "only a person's comment can request a preview")
    if not positive_int(user.get("id")):
        raise Refused("denied", "the comment author's id is not valid")
    login = user.get("login")
    if not isinstance(login, str) or LOGIN_PATTERN.fullmatch(login) is None:
        raise Refused("denied", "the comment author's login is not valid")
    if not positive_int(comment.get("id")):
        raise Refused("denied", "the comment id is not valid")
    return Request(pr=issue["number"], comment_id=comment["id"], login=login, user_id=user["id"],
                   commit=bound.group(1) if bound else None)


def read_event(env: Mapping[str, str]) -> object:
    """The event payload at ``$GITHUB_EVENT_PATH``; ``None`` when it cannot be read."""
    try:
        return json.loads(Path(env.get("GITHUB_EVENT_PATH", "")).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def main(env: Mapping[str, str]) -> int:
    event = read_event(env)
    try:
        request = check(event_name=env.get("GITHUB_EVENT_NAME", ""), event=event,
                        repository=env.get("GITHUB_REPOSITORY", ""), run_attempt=env.get("GITHUB_RUN_ATTEMPT", ""))
    except Refused as refused:
        title = "Preview request ignored" if refused.kind == "ignored" else "Preview request refused"
        actions.annotate("error", title, refused.message)
        return 1
    actions.write_outputs(env, {"pr": str(request.pr), "comment-id": str(request.comment_id),
                                "requester-login": request.login, "requester-id": str(request.user_id),
                                "commit": request.commit or ""})
    named = f"commit {request.commit}" if request.commit else "no commit in the accepted form"
    print(f"/preview request by {request.login} (id {request.user_id}) on PR #{request.pr}, naming {named}")
    return 0
