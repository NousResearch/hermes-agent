"""The ``report`` and ``verdict`` steps: the run's machine-readable result and its conclusion.

``report`` reads only job results and job outputs (``needs.<job>``), the run variables and,
for the request when ``auth`` did not succeed, the event payload; it never reads an artifact.
Every value is validated before it enters ``preview-result.json`` or the job summary: an
invalid value becomes ``null`` (or ``unknown`` for an outcome), so nothing a PR or a build leg
controls is written unchecked. Tags are rendered again from the validated base, PR and head.
The PR title and body are never read. ``verdict`` is the run's conclusion: green only when
both variants are available.

Status precedence: the request (``ignored``, ``denied``), then admission (``busy``,
``not-started``), then the publish outcomes (``published``, ``already-published``,
``partial``, ``failed``).
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from scripts.ci.docker_preview import actions, gate, oci, pr, registry, stamp, tags

VARIANTS = ("slim", "desktop")
OUTCOMES = frozenset({"published", "existing", "conflict", "stale-head", "closed", "missing", "error"})
AVAILABLE = frozenset({"published", "existing"})
JOB_RESULTS = frozenset({"success", "failure", "cancelled", "skipped"})
DECISIONS = frozenset({"proceed", "busy", "unavailable"})
GREEN = frozenset({"published", "already-published"})
RUN_URL = "https://github.com/NousResearch/hermes-agent/actions/runs/"
RESULT_NAME = "preview-result.json"
_ID = re.compile(r"[1-9][0-9]{0,15}")
_DETAIL = re.compile(r"[A-Za-z0-9 .,:;/#()'_+=-]{1,300}")
_MAX_ID = 2**53 - 1


def safe_id(value: object) -> int | None:
    """A positive id of at most 2^53-1 written in canonical decimal, else None."""
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or _ID.fullmatch(value) is None or int(value) > _MAX_ID:
        return None
    return int(value)


def _match(pattern: re.Pattern[str], value: str | None) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _job(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(f"{name.upper()}_RESULT")
    return value if value in JOB_RESULTS else None


def _request(env: Mapping[str, str]) -> tuple[dict, int | None]:
    """The request record and the PR number, from auth's outputs or else the event payload."""
    event = gate.as_object(gate.read_event(env))
    comment = gate.as_object(event.get("comment"))
    user = gate.as_object(comment.get("user"))
    issue = gate.as_object(event.get("issue"))
    login = env.get("REQUESTER_LOGIN") or user.get("login")
    number = safe_id(env.get("PR") or issue.get("number"))
    request = {
        "commentId": safe_id(env.get("COMMENT_ID") or comment.get("id")),
        "login": login if isinstance(login, str) and gate.LOGIN_PATTERN.fullmatch(login) else None,
        "userId": safe_id(env.get("REQUESTER_ID") or user.get("id")),
        "authorized": env.get("AUTH_RESULT") == "success",
    }
    return request, number if number is not None and number <= gate.MAX_PR else None


# resolve-pr's refusal of a member's command (auth's ``refusal`` output): why no commit was bound.
REFUSALS = {
    "malformed": "the comment did not name the PR's head commit as /preview and its full SHA",
    "not-head": "the commit in the comment is not the PR's current head",
}


def _refusal(env: Mapping[str, str]) -> tuple[str, str]:
    """Why ``auth`` did not succeed: the gate's own verdict on the event, then resolve-pr's refusal
    of the command, else not authorized."""
    try:
        gate.check(event_name=env.get("GITHUB_EVENT_NAME", "issue_comment"), event=gate.read_event(env),
                   repository=env.get("GITHUB_REPOSITORY", ""), run_attempt=env.get("GITHUB_RUN_ATTEMPT", ""))
    except gate.Refused as refused:
        return refused.kind, refused.message
    if env.get("AUTH_RESULT") == "cancelled":
        return "failed", "auth was cancelled"
    refusal = env.get("REFUSAL")
    if refusal in REFUSALS:
        return "denied", REFUSALS[str(refusal)]
    return "denied", "the request was not authorized, or its PR could not be resolved"


def _variants(env: Mapping[str, str], slim: str | None) -> dict:
    published = env.get("PUBLISH_RESULT") in ("success", "failure", "cancelled")
    result = {}
    for variant in VARIANTS:
        upper = variant.upper()
        tag = None if slim is None else (slim if variant == "slim" else f"{slim}-desktop")
        outcome = env.get(f"{upper}_OUTCOME")
        if not published:
            outcome = "not-attempted"
        elif outcome not in OUTCOMES:
            outcome = "unknown"
        result[variant] = {
            "tag": tag,
            "ref": None if tag is None else f"{registry.IMAGE}:{tag}",
            "outcome": outcome,
            "digest": _match(registry.DIGEST_PATTERN, env.get(f"{upper}_DIGEST")),
            "detail": _match(_DETAIL, env.get(f"{upper}_DETAIL")),
        }
    return result


def _publish_status(env: Mapping[str, str], variants: dict) -> tuple[str, str | None]:
    outcomes = {variant: variants[variant]["outcome"] for variant in VARIANTS}
    available = [variant for variant in VARIANTS if outcomes[variant] in AVAILABLE]
    if len(available) == 2:
        return ("already-published" if set(outcomes.values()) == {"existing"} else "published"), None
    if len(available) == 1:
        other = next(variant for variant in VARIANTS if variant not in available)
        return "partial", f"only {available[0]} is available; {other}: {outcomes[other]}"
    for job in ("plan", "build", "publish"):
        if _job(env, job) in ("failure", "cancelled"):
            planned = oci.parse_variants(env.get("VARIANTS", "")) or []
            legs = f" ({', '.join(planned)})" if job == "build" and planned else ""
            return "failed", f"{job}{legs} {_job(env, job)}; no variant of this run was published"
    return "failed", f"slim: {outcomes['slim']}, desktop: {outcomes['desktop']}"


def build_result(env: Mapping[str, str]) -> dict:
    request, number = _request(env)
    head_sha = _match(pr.SHA_PATTERN, env.get("HEAD_SHA"))
    base = env.get("BASE")
    try:
        slim = tags.render(base, number, head_sha) if number and head_sha and base else None
    except tags.PreviewTagError:
        slim, base = None, None
    if slim is None:
        base = None
    decision = env.get("DECISION") if env.get("DECISION") in DECISIONS else None
    run_id = safe_id(env.get("GITHUB_RUN_ID"))
    variants = _variants(env, slim)
    if env.get("AUTH_RESULT") != "success":
        status, error = _refusal(env)
    elif env.get("ADMIT_RESULT") != "success":
        busy = decision == "busy"
        status = "busy" if busy else "not-started"
        error = "another preview run for this PR is in progress" if busy else "the request could not be admitted"
    else:
        status, error = _publish_status(env, variants)
    return {
        "schema": 1,
        "status": status,
        "repository": gate.REPOSITORY,
        "pr": number,
        "headSha": head_sha,
        "headRepo": _match(pr.REPO_NAME_PATTERN, env.get("HEAD_REPO")),
        "request": request,
        "base": base,
        "version": _match(stamp.VERSION_PATTERN, env.get("VERSION")),
        "registry": registry.REGISTRY,
        "imageRepository": registry.REPOSITORY,
        "platform": "linux/amd64",
        "variants": variants,
        "jobs": {job: _job(env, job) for job in ("auth", "plan", "build", "publish")},
        "admission": {"decision": decision,
                      "activeRunId": safe_id(env.get("ACTIVE_RUN_ID")) if decision == "busy" else None},
        "comment": {"ackCommentId": safe_id(env.get("ACK_COMMENT_ID"))},
        "run": {"id": run_id, "attempt": safe_id(env.get("GITHUB_RUN_ATTEMPT")),
                "url": None if run_id is None else f"{RUN_URL}{run_id}",
                "workflowSha": _match(pr.SHA_PATTERN, env.get("GITHUB_WORKFLOW_SHA"))},
        "error": error,
    }


def _code(value: object) -> str:
    return "–" if value is None else f"`{str(value).replace('`', '')}`"


def summary(data: dict) -> str:
    request = data["request"]
    lines = [
        f"### Docker preview: {data['status']}",
        "",
        f"PR #{data['pr']} at {_code(data['headSha'])} from {_code(data['headRepo'])}, requested by "
        f"{_code(request['login'])} (id {request['userId']}, comment {request['commentId']}).",
        "",
        "| variant | ref | outcome | digest | detail |",
        "|---|---|---|---|---|",
    ]
    for variant, value in data["variants"].items():
        # The detail matched _DETAIL (no backtick or pipe); it says whether "existing" compared bytes.
        lines.append(f"| {variant} | {_code(value['ref'])} | {value['outcome']} | {_code(value['digest'])} | "
                     f"{value['detail'] or '–'} |")
    lines += ["", "```json", json.dumps(data, indent=2), "```", ""]
    return "\n".join(lines)


def main(env: Mapping[str, str]) -> int:
    data = build_result(env)
    target = Path(env["RUNNER_TEMP"]) / RESULT_NAME
    partial = target.with_name(f"{RESULT_NAME}.partial")
    partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, target)
    actions.append_summary(env, summary(data))
    print(f"preview result: {data['status']}")
    return 0


def verdict(env: Mapping[str, str]) -> int:
    try:
        status = json.loads((Path(env.get("RUNNER_TEMP", "")) / RESULT_NAME).read_text(encoding="utf-8-sig"))["status"]
    except (OSError, ValueError, KeyError, TypeError):
        status = None
    if status in GREEN:
        return 0
    actions.annotate("error", "Preview not published", f"status: {status}")
    return 1
