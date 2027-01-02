#!/usr/bin/env python3
"""Block a PR that grants or retires trust in a plugin or agent catalog entry until a named maintainer approves.

``tier: official`` and ``tier: verified`` are a trust claim Hermes shows at install time (and the
only tiers that may set ``default: true``, which installs an entry in every home), so only Nous
may grant them. A PR needs an approval from one of ``APPROVERS`` when it grants or retires that trust:
adds an entry at a trusted tier, moves an entry onto, off or between them, deletes a trusted entry or
renames its file (installs follow an entry by name, and either frees the name), changes the ``name``,
``repo`` or ``subdir`` of a trusted entry, sets or changes ``default`` (``true`` or a version spec like
``">=0.24.0"``), changes ``platforms``, ``requires_hermes`` or ``category`` on an entry with ``default``
on (they decide which homes install it, and when), takes a plugin or agent off ``removed.yaml``,
or touches a catalog YAML file whose path is not all lower case (a checkout that ignores letter case writes
``Plugin-Catalog/removed.yaml`` over the real list). The same holds
for ``reviewed_scan_findings`` (scanner findings a maintainer read and let through at the pin): a PR
that leaves an entry carrying the list and changes anything in it beyond display-only keys (the
list itself, repo, sha, subdir, ...) is a maintainer's review statement about that content, so a
named approver makes it. ``reviewed_auto_apply`` (active installs take this pin without a consent prompt)
is gated the same way, whatever its value; dropping either field is not. Pin bumps and other edits of an
entry already at its tier, dropping a ``default``, and deleting, renaming or otherwise editing a
``community`` entry do not, nor does adding a ``removed.yaml`` row or spelling a listed repo another way.
A rename counts as a deleted entry and a new one, whatever its content. An entry or a ``removed.yaml``
that cannot be read, before or after the change, or a PR file list GitHub truncated, is gated (fail closed).

``agent-catalog/`` entries follow the same rules. A bundled agent's package lives in this repository
(``agent-catalog/bundled/``) rather than behind a pin, so at any tier a change to a file there is gated too,
and so is a listing that starts or stops using a bundled package or is deleted.

The verdict is a commit status (``CONTEXT``) on the head commit, so it is shared by every open PR
into the default branch with that head, and is judged across all of them (``verdict``). It is posted by
plugin-catalog-trusted-tier.yml, which runs from the default branch (``workflow_run``, woken by
plugin-catalog-review-relay.yml on every PR push and review): everything here reads the PR through the API and never checks out or runs PR
code, so a PR cannot rewrite the gate judging it.

    catalog_trusted_tier_approval.py --sha SHA --base main --relay-title 'Relay PR N'
    catalog_trusted_tier_approval.py --base main --missed-since 2026-12-31T00:00:00Z

The second form judges nothing: it lists the heads whose gate run died without a verdict (``missed_heads``),
and the workflow then judges each one with the first form.

Env: ``GITHUB_REPOSITORY``, ``GH_TOKEN`` (statuses: write), optional ``RUN_URL``.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from ruamel.yaml import YAML, YAMLError

CONTEXT = "Plugin catalog trusted-tier approval"
TRUSTED_TIERS = ("official", "verified")
# Keyed by account id, not login: a login can be renamed and then claimed by someone else.
APPROVERS = {127238744: "teknium1", 274530371: "unsupportedpastels"}
# The review states that set a reviewer's standing verdict; COMMENTED leaves it unchanged, as on GitHub.
_DECISIVE = ("APPROVED", "CHANGES_REQUESTED", "DISMISSED")
_UNREADABLE = "<unreadable>"

# (method, api path, json body) -> (http status, parsed json)
Fetch = Callable[[str, str, dict | None], tuple[int, Any]]


# The job is killed at 10 minutes; a run that cannot be answered before then ends at once instead, and
# the scheduled pass picks its head up.
RATE_LIMIT_WAIT_S = 420


def _rate_limit_wait(exc: urllib.error.HTTPError) -> float | None:
    """Seconds GitHub asks to wait before repeating a request it refused for its rate limit; None when the
    refusal is anything else (a missing permission is a 403 too). Prints GitHub's own reason either way."""
    headers = exc.headers
    try:
        reason = str(json.loads(exc.read())["message"])
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        reason = "no reason given"
    seen = {name: headers.get(name) for name in
            ("Retry-After", "X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset", "X-RateLimit-Resource")}
    print(f"GitHub refused {exc.url} with HTTP {exc.code}: {reason!r} {seen}", flush=True)
    retry_after, reset = str(seen["Retry-After"]), str(seen["X-RateLimit-Reset"])
    if retry_after.isascii() and retry_after.isdecimal():
        return float(retry_after)
    if seen["X-RateLimit-Remaining"] == "0" and reset.isascii() and reset.isdecimal():
        return max(float(reset) - time.time(), 0) + 1
    # The secondary limit may name no time; GitHub's docs ask for at least a minute then.
    return 60 if exc.code == 429 or "rate limit" in reason.lower() else None


def github_fetch(token: str) -> Fetch:
    give_up = time.monotonic() + RATE_LIMIT_WAIT_S

    def fetch(method: str, path: str, body: dict | None) -> tuple[int, Any]:
        request = urllib.request.Request(
            f"https://api.github.com{path}", method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        # Reposting this exact commit/status/context has the same verdict; do not rerun
        # the policy evaluation or retry permission errors and missing objects.
        attempt = 0
        while True:
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return 404, None
                if exc.code in (403, 429):
                    wait = _rate_limit_wait(exc)
                    if wait is None:
                        raise
                    wait += random.uniform(0, 10)  # every waiting run is told the same second
                    if time.monotonic() + wait > give_up:
                        print(f"::error::GitHub's API rate limit is used up for another {wait:.0f}s: no verdict was "
                              "posted. The next scheduled run of this workflow retries this head.", flush=True)
                        raise
                    print(f"Waiting {wait:.0f}s for the rate limit.", flush=True)
                    time.sleep(wait)
                    continue
                if exc.code not in (502, 503, 504) or attempt == 2:
                    raise
                exc.close()
            except http.client.RemoteDisconnected:
                if attempt == 2:
                    raise
            time.sleep(2**attempt)
            attempt += 1
    return fetch


def _get(fetch: Fetch, path: str) -> Any:
    status, data = fetch("GET", path, None)
    if status != 200:
        raise RuntimeError(f"GET {path}: HTTP {status}")
    return data


def _pages(fetch: Fetch, path: str) -> list[dict]:
    items: list[dict] = []
    page = 1
    while True:
        batch = _get(fetch, f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def _entry(fetch: Fetch, repo: str, path: str, ref: str) -> dict | str | None:
    """The entry mapping at ``ref``; None when the file does not exist there, ``_UNREADABLE``
    when it exists but is not a YAML mapping."""
    status, data = fetch("GET", f"/repos/{repo}/contents/{urllib.parse.quote(path)}?ref={ref}", None)
    if status == 404:
        return None
    if status != 200 or not isinstance(data, dict) or data.get("encoding") != "base64":
        return _UNREADABLE
    reader = YAML(typ="safe")
    reader.version = (1, 1)  # as Hermes reads the catalog: ``default: yes`` is true
    try:
        entry = reader.load(base64.b64decode(data["content"]).decode("utf-8"))
    except (YAMLError, UnicodeDecodeError, ValueError):
        return _UNREADABLE
    return entry if isinstance(entry, dict) else _UNREADABLE


def _changed(before: dict, new: dict, *keys: str) -> bool:
    """Whether Hermes reads any of ``keys`` differently in ``new``: a missing key, ``""`` and ``[]`` are
    one value, and an entry without a ``category`` is a ``desktop`` one."""
    missing = {"category": "desktop"}
    return any((before.get(key) or missing.get(key)) != (new.get(key) or missing.get(key)) for key in keys)


def _grant(old: dict | str | None, new: dict | str | None) -> str | None:
    """What trust the change grants or retires: a move onto, off or between the trusted tiers, a trusted
    entry gone from its path (``new`` is None) or pointed at another source, ``default`` (installed in
    every home) set or changed, or a default entry's reach changed. None when it does none of these."""
    if isinstance(old, str) or isinstance(new, str):
        return f"{_UNREADABLE} entry"
    before = old or {}
    old_tier = str(before.get("tier") or "community")
    # Installs follow an entry by name, so one that had a trusted tier does not give its name up freely.
    if new is None:
        held = old_tier if old_tier in TRUSTED_TIERS else "bundled" if before.get("bundled") is True else None
        return f"{held} entry deleted or renamed away" if held else None
    tier = str(new.get("tier") or "community")
    if tier != old_tier and (tier in TRUSTED_TIERS or old_tier in TRUSTED_TIERS):
        return f"{old_tier if before else 'new entry'} -> {tier}"
    hosted = new.get("bundled") is True
    if hosted != (before.get("bundled") is True):
        return f"{tier} agent {'now uses a' if hosted else 'no longer uses its'} bundled package"
    if old_tier in TRUSTED_TIERS and _changed(before, new, "name", "repo", "subdir"):
        return f"{old_tier} entry points at another name, repo or subdir"
    default = new.get("default")
    if default not in (None, False):
        if default != before.get("default"):
            return "default: true newly set" if default is True else "default: version spec set or changed"
        # What ``hermes_cli.default_plugins`` reads, besides ``default`` and ``tier``, to pick the homes.
        if _changed(before, new, "platforms", "requires_hermes", "category"):
            return "default entry changes platforms, requires_hermes or category"
    if new.get("reviewed_scan_findings") and _beyond_display(before, new):
        return "reviewed_scan_findings applied at this pin"
    # Any value but null counts, falsy ones too: the validator rejects a malformed one, this gate never waves it by.
    if new.get("reviewed_auto_apply") is not None and _beyond_display(before, new):
        return "reviewed_auto_apply applied at this pin"
    return None


# Keys that only change how an entry is shown, never what is cloned, scanned, installed or loaded.
# An allowlist rather than a list of locating keys: a key added to the schema later (or one this
# gate has not heard of) changes a reviewed entry only with a named approval, so it fails closed.
DISPLAY_ONLY_KEYS = frozenset(
    {"description", "title", "category", "docs_url", "image", "screenshots", "readme", "known_issues"})


def _beyond_display(before: dict, new: dict) -> bool:
    """Whether ``new`` differs from ``before`` in any key outside ``DISPLAY_ONLY_KEYS``: a
    reviewed exemption is a statement about one plugin's content (repo, sha and subdir together),
    so moving any of them points it at content no maintainer read."""
    return any(before.get(key) != new.get(key) for key in (set(before) | set(new)) - DISPLAY_ONLY_KEYS)


_REMOVED_LISTS = ("plugin-catalog/removed.yaml", "agent-catalog/removed.yaml")


def _is_entry(path: str) -> bool:
    lowered = path.lower()  # Windows loads ``x.YAML`` too
    return (lowered.startswith(("plugin-catalog/", "agent-catalog/")) and path.count("/") == 1
            and lowered.endswith((".yaml", ".yml")) and path not in _REMOVED_LISTS)


_SCP_URL_RE = re.compile(r"^(?:[^@/\s]+@)?([^:/\s]+):(?!//)(.+)$")  # git@host:owner/repo


def _normalize_repo(url: str) -> str:
    """``hermes_cli.plugin_catalog._normalize_repo``: which spellings of a repo URL Hermes blocks as one.
    Copied because this script runs on its own, without the rest of the checkout; a test compares the two."""
    text = url.strip()
    scp = _SCP_URL_RE.match(text)
    if scp:
        host, path = scp.group(1), scp.group(2)
    else:
        try:
            parts = urllib.parse.urlsplit(text) if "://" in text else None
        except ValueError:
            parts = None
        host, path = (parts.hostname or "", parts.path) if parts else ("", text)
    host = host.lower().removeprefix("www.")
    path = path.strip("/").removesuffix(".git").rstrip("/").lower()
    return f"{host}/{path}" if host else path


def _blocked(path: str, removed_list: dict | str | None) -> set[str]:
    """What the ``removed.yaml`` at ``path`` refuses, as Hermes matches it: names exactly, repos in any
    spelling. A plugin row counts only with a name, an agent row also with just a repo. A missing or broken
    list refuses nothing."""
    listed = removed_list.get("removed") if isinstance(removed_list, dict) else None
    rows = [row for row in (listed if isinstance(listed, list) else [])
            if isinstance(row, dict) and (row.get("name") or path.startswith("agent-catalog/"))]
    return ({f"name {row['name']}" for row in rows if row.get("name")}
            | {f"repo {_normalize_repo(str(row['repo']))}" for row in rows if row.get("repo")})


_BUNDLED = "agent-catalog/bundled/"


def _bundled_agents(files: list[dict]) -> list[str]:
    """The agents whose shipped files the PR adds, edits, deletes or renames."""
    paths = [c.get(key) or "" for c in files for key in ("filename", "previous_filename")]
    # Without letter case: Windows and macOS merge ``agent-catalog/Bundled/`` into the real directory.
    return sorted({path[len(_BUNDLED):].split("/")[0] for path in paths if path.lower().startswith(_BUNDLED)})


MAX_ENTRIES_READ = 300


def gated_entries(fetch: Fetch, repo: str, pr: dict) -> list[str]:
    """``path: what`` for each entry whose trust the PR grants or retires (``_grant``) or that it takes
    off the removal list."""
    head = pr["head"]["sha"]
    compare = _get(fetch, f"/repos/{repo}/compare/{pr['base']['sha']}...{head}")
    base = compare["merge_base_commit"]["sha"]
    files = _pages(fetch, f"/repos/{repo}/pulls/{pr['number']}/files")
    # The files endpoint stops at 3,000 entries without saying so; an entry past the cap would
    # read as ungated, so an incomplete list is gated as a whole (fail closed).
    gated = [] if len(files) >= pr["changed_files"] else [
        f"the PR file list stops at {len(files)} of {pr['changed_files']} files"]
    gated += [f"{_BUNDLED}{name}: bundled agent package changed" for name in _bundled_agents(files)]
    touched = dict.fromkeys(path for c in files for path in (c["filename"], c.get("previous_filename")) if path)
    # A checkout that ignores letter case writes another spelling over the real file, whatever it says.
    gated += [f"{path}: catalog file paths are lower case" for path in sorted(touched)
              if _is_entry(path) and path != path.lower()]
    for path in (path for path in _REMOVED_LISTS if path in touched):
        listed = _entry(fetch, repo, path, base)
        if listed == _UNREADABLE:
            gated.append(f"{path}: {_UNREADABLE} before the change")
        kept = _entry(fetch, repo, path, head)
        lifted = _blocked(path, listed) - _blocked(path, kept)
        if kept == _UNREADABLE and not lifted:
            gated.append(f"{path}: {_UNREADABLE} after the change")
        gated += [f"{path}: no longer blocks {item}" for item in sorted(lifted)]
    entries = [path for path in touched if _is_entry(path)]  # a rename is read at both of its paths
    # Each entry costs two API reads from the repository's shared hourly budget; a PR changing
    # more is gated as a whole rather than read (fail closed, bounded cost).
    if len(entries) > MAX_ENTRIES_READ:
        return gated + [f"{len(entries)} catalog entries changed (over {MAX_ENTRIES_READ} are not read)"]
    for path in entries:
        grant = _grant(_entry(fetch, repo, path, base), _entry(fetch, repo, path, head))
        if grant:
            gated.append(f"{path}: {grant}")
    return gated


def approved_by(reviews: list[dict], sha: str) -> list[str]:
    """Logins in ``APPROVERS`` whose latest decisive review (API order is oldest first) approves
    commit ``sha`` itself: an approval of an earlier head never vouches for a new one, whatever
    the repository's dismiss-stale-reviews setting is."""
    verdict: dict[int, dict] = {}
    for review in reviews:
        user_id = (review.get("user") or {}).get("id")
        if user_id in APPROVERS and review.get("state") in _DECISIVE:
            verdict[user_id] = review
    return [APPROVERS[user_id] for user_id, review in verdict.items()
            if review["state"] == "APPROVED" and review.get("commit_id") == sha]


def verdict(fetch: Fetch, repo: str, prs: list[dict]) -> tuple[str, str]:
    """(commit status state, description) for one head commit, judged across the open PRs into
    the default branch that have it as their head.

    The status belongs to the commit, and so does the approval: every such PR lands the same
    commit on the same branch, so what it grants is read once, and a named approver's standing
    approval of that commit on any of them approves it. A duplicate PR at the same head can neither
    green it without a named approval nor hold an approved head red. Every PR's reviews are read:
    which PR copied which cannot be told apart, and the PR count is already bounded by the lookups
    in ``find_prs`` (one search page plus one branch page), at one reviews read each.
    """
    judged = sorted(prs, key=lambda pr: pr["number"])
    gated = gated_entries(fetch, repo, judged[0])
    for line in gated:
        # Paths are PR-controlled; printed plainly, never inside a workflow command.
        print(f"{judged[0]['head']['sha']} trusted tier: {line}")
    if not gated:
        return "success", ("No catalog change needs a named approval (tier, source, deletion, rename, default, "
                           "removed.yaml, reviewed findings/auto-apply, path case)")
    approvers = sorted({name for pr in judged for name in
                        approved_by(_pages(fetch, f"/repos/{repo}/pulls/{pr['number']}/reviews"),
                                    pr["head"]["sha"])})
    if approvers:
        return "success", f"Trusted tier approved by {', '.join(approvers)}"
    names = " or ".join(APPROVERS.values())
    return "failure", f"{len(gated)} trusted-tier change(s) need approval from {names}"


SEARCH_ATTEMPTS, SEARCH_BACKOFF_S = 3, 10


def _search(fetch: Fetch, repo: str, sha: str) -> list[int]:
    """Open PRs whose commits include ``sha``, by issue search; empty once retries run out.

    Fork PRs from different forks at one head see each other only here, and a PR the index has
    not caught up with yet is still named by its own relay run. Missing one is safe: every PR into
    the default branch at this head lands the same commit, so it gates exactly what the others
    gate, and leaving it out can only drop an approval (red), never grant one.
    """
    query = urllib.parse.urlencode({"q": f"repo:{repo} is:pr is:open {sha}", "per_page": 100})
    for attempt in range(SEARCH_ATTEMPTS):
        try:  # search has its own low rate limit (30 a minute), shared by every gate run
            return [hit["number"] for hit in _get(fetch, f"/search/issues?{query}")["items"]]
        except (OSError, RuntimeError) as exc:
            print(f"PR search failed (attempt {attempt + 1}): {exc}")
            if attempt + 1 < SEARCH_ATTEMPTS:
                time.sleep(SEARCH_BACKOFF_S * 2**attempt)
    return []


def find_prs(fetch: Fetch, repo: str, sha: str, base: str, number: int | None) -> list[dict]:
    """Every open PR into ``base`` whose head is ``sha``; empty once the head has moved.

    The status is keyed by commit, so it speaks for every such PR at once (``verdict`` judges
    them together). PRs into other branches are left out: the ruleset guards only ``base``, and a PR
    into a side branch that already holds an entry would otherwise vouch for one into ``base``.
    ``number`` is the PR the relay ran for. It is needed for fork PRs, which the commit lookup
    does not return and search may not have indexed yet; it is only a lookup hint, since every
    candidate is re-read and filtered.
    """
    candidates = _pages(fetch, f"/repos/{repo}/commits/{sha}/pulls")
    candidates += [_get(fetch, f"/repos/{repo}/pulls/{n}") for n in _search(fetch, repo, sha)]
    if number is not None:
        named = _get(fetch, f"/repos/{repo}/pulls/{number}")
        owner = (named["head"].get("repo") or {}).get("owner", {}).get("login")
        candidates.append(named)
        if owner:  # other PRs from the same fork branch share the head
            query = urllib.parse.urlencode({"state": "open", "head": f"{owner}:{named['head']['ref']}"})
            candidates += _pages(fetch, f"/repos/{repo}/pulls?{query}")
    def judged(pr: dict) -> bool:
        # The commit lookup also returns PRs filed in OTHER repos (a fork's own PR whose head is
        # this branch); they are not ours to judge and `/repos/{repo}/pulls/<n>` 404s on them.
        into_repo = (pr["base"].get("repo") or {}).get("full_name") == repo
        return into_repo and pr["state"] == "open" and pr["head"]["sha"] == sha and pr["base"]["ref"] == base

    # The single-PR read carries changed_files (the lists omit it) and is the authoritative
    # state: a PR retargeted or pushed between the two reads drops out here.
    numbers = sorted({pr["number"] for pr in candidates if judged(pr)})
    fresh = [_get(fetch, f"/repos/{repo}/pulls/{n}") for n in numbers]
    return [pr for pr in fresh if judged(pr)]


def _relayed_into_another_branch(fetch: Fetch, repo: str, sha: str, base: str, number: int | None) -> bool:
    """Whether the relayed PR is open at ``sha`` into a branch other than ``base`` (a stacked PR).

    Its run can only judge a PR into ``base`` that happens to share the head, and that PR's own
    runs post for it. Anything unread (no number, a 404, another head, a failed request) answers
    False, so the run posts pending first as before: skipping it on an error would keep an older
    green after a maintainer withdrew the approval.
    """
    if number is None:
        return False
    try:
        status, pr = fetch("GET", f"/repos/{repo}/pulls/{number}", None)
    except (OSError, http.client.HTTPException):
        return False
    return (status == 200 and pr["state"] == "open" and pr["head"]["sha"] == sha
            and (pr["base"].get("repo") or {}).get("full_name") == repo and pr["base"]["ref"] != base)


def _post(fetch: Fetch, repo: str, sha: str, state: str, description: str) -> None:
    status = {"state": state, "context": CONTEXT, "description": description[:140]}
    if os.environ.get("RUN_URL"):
        status["target_url"] = os.environ["RUN_URL"]
    code, _ = fetch("POST", f"/repos/{repo}/statuses/{sha}", status)
    if code != 201:
        raise RuntimeError(f"posting the commit status: HTTP {code}")


# A job matrix holds at most 256; the rest wait for the next scheduled run.
MAX_MISSED = 100
GATE_WORKFLOW = "plugin-catalog-trusted-tier.yml"


def missed_heads(fetch: Fetch, repo: str, base: str, since: str) -> list[dict[str, str]]:
    """``{sha, title}`` for each open PR head whose gate run failed after ``since`` and that has had no verdict since.

    A failed run posted no verdict, or left its ``pending``: the head stays blocked, or keeps a verdict
    from before the review that woke the run. The run's title names the head and the relayed PR.
    """
    failed: dict[tuple[str, int], str] = {}
    page = 1
    while True:
        runs = _get(fetch, f"/repos/{repo}/actions/workflows/{GATE_WORKFLOW}/runs?status=failure"
                           f"&created=%3E%3D{since}&per_page=100&page={page}")["workflow_runs"]
        for run in runs:
            named = re.fullmatch(r"([0-9a-f]{40}) Relay PR (\d{1,9})", run["display_title"])
            if named:
                key = (named[1], int(named[2]))
                failed[key] = max(failed.get(key, ""), run["created_at"])
        if len(runs) < 100:
            break
        page += 1
    owner, name = repo.split("/")
    missed = []
    heads = sorted(failed.items())
    for start in range(0, len(heads), 50):  # one GraphQL request (its own budget) instead of two REST reads a head
        chunk = heads[start:start + 50]
        fields = " ".join(
            f"p{i}: pullRequest(number: {number}) {{ state baseRefName headRefOid commits(last: 1) {{ nodes {{ commit "
            f"{{ status {{ context(name: {json.dumps(CONTEXT)}) {{ state createdAt }} }} }} }} }} }}"
            for i, ((_, number), _) in enumerate(chunk))
        query = f"{{ repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{ {fields} }} }}"
        _, answer = fetch("POST", "/graphql", {"query": query})
        prs = (answer.get("data") or {}).get("repository")
        if not prs:
            raise RuntimeError(f"reading the missed heads: {answer.get('errors')}")
        for i, ((sha, number), failed_at) in enumerate(chunk):
            pr = prs[f"p{i}"]
            if not pr or (pr["state"], pr["baseRefName"], pr["headRefOid"]) != ("OPEN", base, sha):
                continue
            status = (pr["commits"]["nodes"][0]["commit"]["status"] or {}).get("context")
            if not status or status["state"] == "PENDING" or status["createdAt"] < failed_at:
                missed.append({"sha": sha, "title": f"Relay PR {number}"})
    return missed


def main(argv: list[str] | None = None, fetch: Fetch | None = None) -> int:
    parser = argparse.ArgumentParser(description="Post the trusted-tier approval status.")
    parser.add_argument("--sha", help="the head commit to judge")
    parser.add_argument("--base", required=True, help="the branch the ruleset guards")
    parser.add_argument("--relay-title", default="", help="the relay run's title, 'Relay PR <n>'")
    parser.add_argument("--missed-since", help="only print, as JSON, the heads whose run failed after this UTC time")
    args = parser.parse_args(argv)
    if bool(args.sha) == bool(args.missed_since):
        parser.error("give either --sha or --missed-since")
    repo = os.environ["GITHUB_REPOSITORY"]
    fetch = fetch or github_fetch(os.environ["GH_TOKEN"])

    if args.missed_since:
        heads = json.dumps(missed_heads(fetch, repo, args.base, args.missed_since)[:MAX_MISSED])
        print(f"Heads to judge again: {heads}")
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                output.write(f"heads={heads}\n")
        return 0

    named = re.fullmatch(r"Relay PR (\d+)", args.relay_title)
    number = int(named[1]) if named else None
    side = _relayed_into_another_branch(fetch, repo, args.sha, args.base, number)
    # Pending first, before any lookup: a run that dies mid-way (an API error, a relay title
    # naming a missing PR) must leave the head blocked, never keep an older green. A run relayed
    # for a PR into another branch posts nothing until it finds a PR into the base: it has no
    # verdict to give, and a pending it never settles would hang that PR's checks forever.
    if not side:
        _post(fetch, repo, args.sha, "pending", "Checking trusted-tier changes")
    prs = find_prs(fetch, repo, args.sha, args.base, number)
    if not prs:
        print("No open PR into the default branch has that head; a newer head's run sets its status.")
        return 0
    if side:
        _post(fetch, repo, args.sha, "pending", "Checking trusted-tier changes")
    state, description = verdict(fetch, repo, prs)
    print(f"{args.sha}: {state}: {description}")
    _post(fetch, repo, args.sha, state, description)
    return 0


if __name__ == "__main__":
    sys.exit(main())
