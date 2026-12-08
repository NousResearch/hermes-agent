"""Preview tags due for deletion: every preview image tag whose pull request closed 14 or more
days ago.

Report only. The Docker Hub token of the publish environment cannot delete tags, so nothing here
deletes or authenticates to Docker Hub: it lists the tags anonymously, reads each pull request
from the GitHub API, and reports the tags due so a maintainer deletes them by hand.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import Message
from typing import Any

from scripts.ci.docker_preview.tags import parse

HUB_TAGS_URL = "https://hub.docker.com/v2/repositories/nousresearch/hermes-agent/tags"
PULLS_URL = "https://api.github.com/repos/NousResearch/hermes-agent/pulls"
_PAGE_SIZE = 100
# A preview is listed for deletion this long after its pull request closed.
KEEP = timedelta(days=14)
# Seconds to wait on a rate-limited answer that names no wait of its own.
_DEFAULT_WAIT = 30
# A request still rate limited after this many waits fails with its status.
_RETRIES = 3
# The longest single wait: three of them still leave the 15-minute job time to list and report.
_MAX_WAIT = 60

# url -> (http status, parsed json body); GET only.
Get = Callable[[str], tuple[int, Any]]
# url -> (http status, parsed json body, response headers with lower-case names); GET only.
Fetch = Callable[[str], tuple[int, Any, Mapping[str, str]]]


@dataclass(frozen=True)
class DueTag:
    tag: str
    pr: int
    closed_at: datetime | None
    days: int


def _read(get: Get, url: str) -> Any:
    status, body = get(url)
    if status != 200:
        raise RuntimeError(f"GET {url}: HTTP {status}")
    return body


def hub_tags(get: Get) -> list[dict]:
    """Every tag of the repository, page by page until Docker Hub names no next page or answers an
    empty one."""
    entries: list[dict] = []
    page = 1
    while True:
        body = _read(get, f"{HUB_TAGS_URL}?page_size={_PAGE_SIZE}&page={page}")
        entries.extend(body["results"])
        if not body["results"] or not body["next"]:
            return entries
        page += 1


def due_tags(entries: list, get: Get, now: datetime) -> list[DueTag]:
    """The listed preview tags whose pull request closed ``KEEP`` or longer before ``now``.

    A PR number that is not a pull request (GitHub answers 404: an issue, or no such number)
    has no close date; its tags are listed once the newest of them was pushed ``KEEP`` ago (tags
    without a push time don't count, and with none at all they are kept).
    """
    by_pr: dict[int, list[dict]] = {}
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        # The listing is JSON: an entry may be no object or lack its name, and parse takes only a string.
        if not isinstance(name, str):
            continue
        preview = parse(name)
        # Only a full contract match is a preview: releases, aliases and every other name stay.
        if preview is None:
            continue
        by_pr.setdefault(preview.pr, []).append(entry)
    due = []
    for pr, tags in by_pr.items():
        url = f"{PULLS_URL}/{pr}"
        status, pull = get(url)
        if status == 404:
            closed_at = None
            pushed = [datetime.fromisoformat(tag["tag_last_pushed"]) for tag in tags
                      if tag.get("tag_last_pushed") is not None]
            # Nothing dates a number none of whose tags has a push time, so its tags are kept.
            if not pushed:
                continue
            since = max(pushed)
        else:
            if status != 200:
                raise RuntimeError(f"GET {url}: HTTP {status}")
            # A reopened pull request is open again, whatever close date it still carries.
            if pull["state"] != "closed":
                continue
            closed_at = since = datetime.fromisoformat(pull["closed_at"])
        if now - since >= KEEP:
            due.extend(DueTag(tag=tag["name"], pr=pr, closed_at=closed_at, days=(now - since).days) for tag in tags)
    return due


def _row(tag: DueTag) -> str:
    closed = tag.closed_at.date().isoformat() if tag.closed_at else "not a pull request"
    return f"| `{tag.tag}` | #{tag.pr} | {closed} | {tag.days} |"


def report(get_hub: Get, get_github: Get, now: datetime) -> tuple[str, int]:
    """The job summary (markdown) and the exit code: 1 while any preview tag is due, else 0."""
    due = due_tags(hub_tags(get_hub), get_github, now)
    lines = ["## Preview tags due for deletion", ""]
    if not due:
        lines.append("No preview tag is due for deletion.")
        return "\n".join(lines) + "\n", 0
    lines += [
        f"{len(due)} preview tags of {len({tag.pr for tag in due})} PR numbers are due for deletion.",
        "",
        "Nothing was deleted: the Docker Hub token cannot delete tags. Delete these tags by hand on Docker Hub"
        " (nousresearch/hermes-agent); this check stays red until they are gone. A number that is not a pull"
        " request has no close date, so its days count from its newest tag push.",
        "",
        "| Tag | PR | Closed | Days since close |",
        "|---|---|---|---|",
        *(_row(tag) for tag in due),
    ]
    return "\n".join(lines) + "\n", 1


def rate_limited(fetch: Fetch, sleep: Callable[[float], None], clock: Callable[[], float]) -> Get:
    """``fetch`` as a ``Get`` that waits (``sleep``, seconds) and asks again while it is rate limited;
    ``clock`` is the epoch time."""
    def get(url: str) -> tuple[int, Any]:
        status, body, headers = fetch(url)
        for _ in range(_RETRIES):
            if not _is_rate_limit(status, headers):
                break
            sleep(max(0, min(_wait(headers, clock()), _MAX_WAIT)))
            status, body, headers = fetch(url)
        return status, body
    return get


def _is_rate_limit(status: int, headers: Mapping[str, str]) -> bool:
    """429, or GitHub's 403 for an exhausted or secondary rate limit; any other 403 is a real refusal."""
    if status == 403:
        return headers.get("x-ratelimit-remaining") == "0" or "retry-after" in headers
    return status == 429


def _wait(headers: Mapping[str, str], now: float) -> float:
    """Seconds a rate-limited answer asks to wait; ``now`` is the epoch time."""
    if "retry-after" in headers:
        return float(headers["retry-after"])
    if "x-ratelimit-reset" in headers:
        return float(headers["x-ratelimit-reset"]) - now
    return _DEFAULT_WAIT


def http_get(headers: dict[str, str]) -> Fetch:
    """A GET-only fetch: the status, parsed JSON body and headers, or an HTTP error's status, None and headers."""
    def get(url: str) -> tuple[int, Any, Mapping[str, str]]:
        request = urllib.request.Request(url, method="GET", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.load(response), _lower(response.headers)
        except urllib.error.HTTPError as error:
            return error.code, None, _lower(error.headers)
    return get


def _lower(headers: Message) -> dict[str, str]:
    return {name.lower(): value for name, value in headers.items()}
