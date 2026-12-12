#!/usr/bin/env python3
"""Close the Jira issues that a published stable release fixed.

``security-findings-jira.yml`` files one Jira issue per Dependabot alert and per privately reported
security advisory, labelled ``github-security-finding`` plus ``<repo>-dependabot-<number>`` or the
advisory's GHSA id. ``release-security-jira.yml`` runs this after stable releases. For every such
issue still open, it finds the fix and the first published stable release that contains it, i.e.
the release whose changes since the previous stable release brought the fix, then comments that
release and the evidence on the issue and moves it to a done status.

The fix is:

- Dependabot alert: once GitHub marks it ``fixed``, the newest first-parent commit on
  ``--main-ref`` that touched the alert's manifest no later than ``fixed_at``.
- Security report: any released commit whose message names the advisory's GHSA or CVE id
  (reverts and reverted commits aside; a cherry-pick onto a ``release/*`` line counts); without
  one, a *published* advisory's patched version of this repository's package, matched on its own
  minor line. A triage report's patched versions are the reporter's guess and never count.

Keying on the release that contains the fix rather than on whichever release triggered the run
makes every publication path count (a release published later by ``release.py publish`` or by the
sequencer flushing older green releases) and heals a missed run. Releases are the published,
non-prerelease ``vX.Y.Z`` tags; the legacy CalVer tags (``v2026.9.24``) are not versions. A fix that
is in no published release yet (or only cherry-picked onto a ``release/*`` branch) leaves the issue
open for the release that does contain it. Rerunning is harmless: only open issues are looked at.

The repository is public, so its workflow logs are too: only counts, versions and Jira keys are
printed, and error messages carry no advisory id or alert number.

    release_security_jira.py --repo o/r [--main-ref origin/main] [--dry-run]

Run inside a full clone (all tags and the main branch fetched). Reads ``GH_TOKEN`` (Contents,
Dependabot alerts and Repository security advisories: read), ``JIRA_BASE_URL``,
``JIRA_USER_EMAIL``, ``JIRA_API_TOKEN``, ``JIRA_PROJECT_KEY`` and optionally
``JIRA_DONE_TRANSITION`` (transition name; default: the first one into a done status) and
``JIRA_RESOLUTION`` (resolution name to set on the transition).
Exit 0 = done, 1 = something failed (the other issues were still handled), 2 = usage.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

GITHUB_API = "https://api.github.com"
ATTEMPTS = 3
# Per git call. The longest, a `git log --grep` over every release's history, takes seconds; a
# child that stalls past this fails its lookup instead of holding the job to its 20-minute cap.
GIT_TIMEOUT = 300
COMMON_LABEL = "github-security-finding"
PACKAGE = "hermes-agent"  # the package name advisories give this repository's releases
CALVER_MAJOR = 1000  # v2026.9.24 and its line are labels, not versions
_NEXT = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
_IDEMPOTENT_POSTS = ("/rest/api/3/search/jql",)
_STABLE_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
_GHSA = re.compile(r"^GHSA(?:-[23456789cfghjmpqrvwx]{4}){3}$", re.IGNORECASE)
_VERSION_TOKEN = re.compile(r"\d+\.\d+\.\d+")
# Whole ids only: CVE-2026-1234 must not match CVE-2026-12345.
_MENTION = re.compile(r"(?<![\w-])(GHSA(?:-[0-9a-z]{4}){3}|CVE-\d{4}-\d{4,})(?![\w-])",
                      re.IGNORECASE)
_LOG_ENTRY = re.compile(r"([0-9a-f]{40})\x00(.*?)\x1e", re.DOTALL)
_REVERTED = re.compile(r"This reverts commit ([0-9a-f]{40})", re.IGNORECASE)
_PRIVATE_SEGMENT = re.compile(r"/(?:GHSA-[^/]+|\d+)(?=/|$)", re.IGNORECASE)


class RequestFailed(Exception):
    """An API call did not succeed; the message never carries response content or finding ids."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# (method, url, json body or None) -> (parsed json, url of the next page or None)
Fetch = Callable[[str, str, "dict | None"], "tuple[Any, str | None]"]
# git argv (without "git") -> stdout; raises subprocess.CalledProcessError or TimeoutExpired
Git = Callable[[list[str]], str]
GitFailed = (subprocess.CalledProcessError, subprocess.TimeoutExpired)


@dataclass(frozen=True)
class Release:
    version: tuple[int, int, int]
    tag: str
    url: str


@dataclass(frozen=True)
class Fix:
    key: str
    release: Release
    evidence: str


def _error_fields(err: urllib.error.HTTPError) -> str:
    """Names of the fields Jira rejected (its messages may quote finding content, the names cannot)."""
    try:
        fields = json.loads(err.read() or b"{}").get("errors") or {}
    except (ValueError, AttributeError):
        return ""
    if isinstance(fields, dict) and fields:
        return f" (rejected fields: {', '.join(sorted(fields))})"
    return ""


def _retry_after(header: str | None, default: float) -> float:
    try:
        return min(max(float(header or ""), 1.0), 120.0)
    except ValueError:
        return default


def http_fetch(auth_header: str) -> Fetch:
    def fetch(method: str, url: str, body: dict | None) -> tuple[Any, str | None]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, method=method, data=data, headers={
            "Authorization": auth_header, "Accept": "application/json",
            "Content-Type": "application/json", "User-Agent": "hermes-release-security-jira",
            "X-GitHub-Api-Version": "2022-11-28"})
        # Comments and transitions are not idempotent: after a 5xx or a lost response the
        # change may have happened, so only a 429 (rejected outright) is retried for them.
        idempotent = method == "GET" or url.endswith(_IDEMPOTENT_POSTS)
        last, status = "", None
        for attempt in range(ATTEMPTS):
            wait = 5.0 * (attempt + 1)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
                    nxt = _NEXT.search(resp.headers.get("Link") or "")
                    return (json.loads(raw) if raw else {}), (nxt.group(1) if nxt else None)
            except urllib.error.HTTPError as e:
                last, status = f"HTTP {e.code}{_error_fields(e)}", e.code
                if e.code == 429:
                    wait = _retry_after(e.headers.get("Retry-After"), wait)
                elif e.code < 500 or not idempotent:
                    break
            # urllib lets errors raised while reading the response through unwrapped.
            except (OSError, http.client.HTTPException) as e:
                last, status = type(e).__name__, None
                if not idempotent:
                    break
            if attempt + 1 < ATTEMPTS:
                time.sleep(wait)
        # The path only, with advisory ids and alert numbers masked: an unpublished report's id
        # is itself private. Query strings and bodies may name a package.
        path = _PRIVATE_SEGMENT.sub("/<id>", urllib.parse.urlsplit(url).path)
        raise RequestFailed(f"{method} {path}: {last}", status)
    return fetch


def local_git(argv: list[str]) -> str:
    return subprocess.run(["git", *argv], check=True, capture_output=True, timeout=GIT_TIMEOUT,
                          text=True, encoding="utf-8", errors="replace").stdout


def _git_failure(e: subprocess.CalledProcessError | subprocess.TimeoutExpired) -> str:
    """The subcommand and how it failed: its argv past that names commits and tags."""
    how = "timed out" if isinstance(e, subprocess.TimeoutExpired) else f"exited {e.returncode}"
    return f"git {' '.join(e.cmd[1:3])} {how}"


def paginate(fetch: Fetch, url: str) -> Iterator[dict]:
    next_url: str | None = url
    while next_url:
        page, next_url = fetch("GET", next_url, None)
        yield from page


def _version(text: str) -> tuple[int, int, int] | None:
    match = _STABLE_TAG.match(text)
    if not match:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return (major, minor, patch) if major < CALVER_MAJOR else None


def published_releases(fetch: Fetch, repo: str) -> list[Release]:
    """Published stable releases, oldest version first."""
    out = []
    for rel in paginate(fetch, f"{GITHUB_API}/repos/{repo}/releases?per_page=100"):
        version = _version(rel.get("tag_name", ""))
        if version and not rel.get("draft") and not rel.get("prerelease"):
            out.append(Release(version, rel["tag_name"], rel.get("html_url", "")))
    return sorted(out, key=lambda r: r.version)


def open_tracked_issues(jira: Fetch, base: str, project: str) -> dict[str, list[str]]:
    """Open issues the findings workflow filed: key -> labels."""
    jql = (f"project = {json.dumps(project)} AND labels = {json.dumps(COMMON_LABEL)} "
           "AND statusCategory != Done")
    body: dict = {"jql": jql, "fields": ["labels"], "maxResults": 100}
    issues: dict[str, list[str]] = {}
    while True:
        page, _ = jira("POST", f"{base}/rest/api/3/search/jql", body)
        for issue in page.get("issues", []):
            issues[issue["key"]] = issue.get("fields", {}).get("labels", [])
        token = page.get("nextPageToken")
        if not token:
            return issues
        body = {**body, "nextPageToken": token}


class ReleaseIndex:
    """Which published releases contain a commit, and the commit messages they ship."""

    def __init__(self, git: Git, releases: list[Release]):
        self.git = git
        self.releases = releases
        self._mentions: dict[str, list[str]] | None = None

    def first_containing(self, commits: list[str]) -> Release | None:
        """The lowest-versioned published release that contains any of ``commits``.

        Any, not all: a fix cherry-picked onto a release/* line is a different commit from the
        one on main, and no tag holds both.
        """
        # A handful of releases: one cheap ancestry check each beats `git tag --contains`, which
        # walks every one of the thousands of canary tags.
        return next((r for r in self.releases if any(self._contains(r.tag, c) for c in commits)),
                    None)

    def _contains(self, tag: str, commit: str) -> bool:
        try:
            self.git(["merge-base", "--is-ancestor", commit, tag])
        except subprocess.CalledProcessError as e:
            if e.returncode == 1:  # not an ancestor; anything else (a missing ref) is an error
                return False
            raise
        return True

    def first_patched(self, patched: list[tuple[int, int, int]]) -> Release | None:
        """The lowest release at or above a patched version on that version's own minor line."""
        return min((r for r in self.releases for v in patched
                    if r.version[:2] == v[:2] and r.version >= v),
                   key=lambda r: r.version, default=None)

    def mentioning(self, ident: str) -> list[str]:
        """Released commits whose message names a GHSA or CVE id, reverts and reverted ones out."""
        if self._mentions is None:
            # Every release tag, not just the newest: a release/* line is not its ancestor.
            # git filters to mentions and reverts: the full history's messages are ~100 MB.
            out = self.git(["log", "-i", "-E", "--grep=(GHSA|CVE)-|This reverts commit",
                            "--format=%H%x00%B%x1e",
                            *(r.tag for r in self.releases)])
            # Newest first, so a revert is read before the commit it reverts. Dependency bumps
            # quote upstream GHSA ids too, so this output is still tens of MB: walk it in place.
            reverted: set[str] = set()
            self._mentions = {}
            for entry in _LOG_ENTRY.finditer(out):
                sha, message = entry[1], entry[2]
                if message[:6].lower() == "revert":
                    reverted.update(m.lower() for m in _REVERTED.findall(message))
                elif sha not in reverted:
                    for found in {m.lower() for m in _MENTION.findall(message)}:
                        self._mentions.setdefault(found, []).append(sha)
        return self._mentions.get(ident.lower(), [])


def _get(fetch: Fetch, url: str) -> dict | None:
    """The resource, or None when this repository has no such alert or advisory."""
    try:
        return fetch("GET", url, None)[0]
    except RequestFailed as e:
        if e.status == 404:  # e.g. another repository's advisory in the same Jira project
            return None
        raise


def dependabot_fix(fetch: Fetch, index: ReleaseIndex, repo: str, number: int,
                   main_ref: str) -> tuple[Release, str] | None:
    alert = _get(fetch, f"{GITHUB_API}/repos/{repo}/dependabot/alerts/{number}")
    manifest = ((alert or {}).get("dependency") or {}).get("manifest_path")
    if not alert or alert.get("state") != "fixed" or not alert.get("fixed_at") or not manifest:
        return None
    # Pathspec from the repository root whatever the working directory, taken literally.
    fix = index.git(["log", "-1", "--first-parent", "--format=%H",
                     f"--before={alert['fixed_at']}", main_ref, "--",
                     f":(top,literal){manifest}"]).strip()
    release = index.first_containing([fix]) if fix else None
    return (release, f"fixed by commit {fix[:12]}") if release else None


def advisory_fix(fetch: Fetch, index: ReleaseIndex, repo: str,
                 ghsa: str) -> tuple[Release, str] | None:
    adv = _get(fetch, f"{GITHUB_API}/repos/{repo}/security-advisories/{ghsa}")
    if not adv:
        return None
    commits = sorted({sha for ident in (adv.get("ghsa_id"), adv.get("cve_id")) if ident
                      for sha in index.mentioning(ident)})
    if commits:
        release = index.first_containing(commits)
        shas = ", ".join(sorted(sha[:12] for sha in commits))
        return (release, f"referenced by commit(s) {shas}") if release else None
    # Without a commit, trust only a published advisory's patched versions, and only those of
    # this repository's own package: a triage report's are the reporter's guess, and other
    # packages' versions are not Hermes versions.
    if adv.get("state") != "published":
        return None
    patched = [v for vuln in adv.get("vulnerabilities") or []
               if (vuln.get("package") or {}).get("name") == PACKAGE
               for token in _VERSION_TOKEN.findall(vuln.get("patched_versions") or "")
               if (v := _version(f"v{token}"))]
    release = index.first_patched(patched)
    return (release, "the published advisory lists it as patched") if release else None


def _issue_fix(fetch: Fetch, index: ReleaseIndex, repo: str, labels: list[str],
               main_ref: str) -> tuple[Release, str] | None:
    dependabot = re.compile(rf"^{re.escape(repo.split('/')[1])}-dependabot-(\d+)$", re.IGNORECASE)
    for label in labels:
        if match := dependabot.match(label):
            found = dependabot_fix(fetch, index, repo, int(match[1]), main_ref)
        elif _GHSA.match(label):
            found = advisory_fix(fetch, index, repo, label)
        else:
            continue
        if found:
            return found
    return None


def find_fixes(fetch: Fetch, index: ReleaseIndex, *, repo: str, issues: dict[str, list[str]],
               main_ref: str) -> tuple[list[Fix], int]:
    """(fixes, number of issues whose lookup failed); one failed lookup stops no other."""
    fixes, failed = [], 0
    for key, labels in sorted(issues.items()):
        try:
            found = _issue_fix(fetch, index, repo, labels, main_ref)
        except RequestFailed as e:
            print(f"error: {key}: {e}", file=sys.stderr)
            failed += 1
            continue
        except GitFailed as e:
            print(f"error: {key}: {_git_failure(e)}", file=sys.stderr)
            failed += 1
            continue
        except (ValueError, KeyError, TypeError) as e:  # an unexpected payload; may quote it
            print(f"error: {key}: unexpected response ({type(e).__name__})", file=sys.stderr)
            failed += 1
            continue
        if found:
            fixes.append(Fix(key, *found))
    return fixes, failed


def _adf(*lines: str) -> dict:
    return {"type": "doc", "version": 1, "content": [
        {"type": "paragraph", "content": [{"type": "text", "text": line}]} for line in lines if line]}


def _done_transition(jira: Fetch, base: str, key: str, name: str) -> str:
    page, _ = jira("GET", f"{base}/rest/api/3/issue/{key}/transitions", None)
    for transition in page.get("transitions", []):
        to_done = ((transition.get("to") or {}).get("statusCategory") or {}).get("key") == "done"
        if (transition.get("name", "").lower() == name.lower()) if name else to_done:
            return transition["id"]
    raise RequestFailed(f"{key}: no {'matching' if name else 'done'} transition")


def close_issue(jira: Fetch, base: str, fix: Fix, *, transition: str, resolution: str) -> None:
    comment = _adf(f"Fixed in {fix.release.tag}, the first stable release containing the fix "
                   f"({fix.evidence}).", fix.release.url,
                   "Closed by the release-security-jira workflow.")
    # The comment rides on the transition: one request, so an issue that cannot close gains no
    # comment, and no new one on every later run.
    body: dict = {"transition": {"id": _done_transition(jira, base, fix.key, transition)},
                  "update": {"comment": [{"add": {"body": comment}}]}}
    if resolution:
        body["fields"] = {"resolution": {"name": resolution}}
    jira("POST", f"{base}/rest/api/3/issue/{fix.key}/transitions", body)


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(f"error: {name} is not set", file=sys.stderr)
        raise SystemExit(2)
    return value


def run(fetch: Fetch, jira: Fetch, git: Git, *, repo: str, main_ref: str, jira_base: str,
        project: str, transition: str, resolution: str, dry_run: bool) -> tuple[list[str], int]:
    """(closed keys, number of issues that failed to look up or close)."""
    releases = published_releases(fetch, repo)
    if not releases:
        print("no published stable release; nothing to do")
        return [], 0
    issues = open_tracked_issues(jira, jira_base, project)
    fixes, failed = find_fixes(fetch, ReleaseIndex(git, releases), repo=repo, issues=issues,
                               main_ref=main_ref)
    print(f"newest release {releases[-1].tag}; {len(issues)} open tracked issue(s), "
          f"{len(fixes)} fixed by a published release")
    if dry_run:
        for fix in fixes:
            print(f"would close {fix.key} ({fix.release.tag})")
        return [], failed
    closed = []
    for fix in fixes:
        try:
            close_issue(jira, jira_base, fix, transition=transition, resolution=resolution)
        except RequestFailed as e:
            print(f"error: {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"closed {fix.key} ({fix.release.tag})")
        closed.append(fix.key)
    return closed, failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--main-ref", default="origin/main", help="ref Dependabot alerts are raised on")
    ap.add_argument("--dry-run", action="store_true", help="report what would close, change nothing")
    args = ap.parse_args(argv)

    basic = base64.b64encode(f"{_env('JIRA_USER_EMAIL')}:{_env('JIRA_API_TOKEN')}".encode()).decode()
    try:
        _, failed = run(
            http_fetch(f"Bearer {_env('GH_TOKEN')}"), http_fetch(f"Basic {basic}"), local_git,
            repo=args.repo, main_ref=args.main_ref, jira_base=_env("JIRA_BASE_URL").rstrip("/"),
            project=_env("JIRA_PROJECT_KEY"),
            transition=os.environ.get("JIRA_DONE_TRANSITION", "").strip(),
            resolution=os.environ.get("JIRA_RESOLUTION", "").strip(), dry_run=args.dry_run)
    except RequestFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except GitFailed as e:
        print(f"error: {_git_failure(e)}", file=sys.stderr)
        return 1
    except (ValueError, KeyError, TypeError) as e:  # an unexpected payload; its text may quote it
        print(f"error: unexpected response ({type(e).__name__})", file=sys.stderr)
        return 1
    if failed:
        print(f"error: {failed} issue(s) could not be looked up or closed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
