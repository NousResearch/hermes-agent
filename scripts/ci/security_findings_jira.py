#!/usr/bin/env python3
"""File a Jira issue for every new Dependabot alert and privately reported security advisory.

The daily ``security-findings-jira.yml`` workflow runs this. "New" means created since the
start of the newest successful run titled ``--run-title`` (the workflow gives dry runs and
``--since`` runs another title, so neither moves the window; with no such run the window is the
last ``--lookback-hours``). Each finding carries a stable Jira
label (``<repo>-dependabot-<number>`` or its GHSA id), and labels already present in the Jira
project are skipped, so overlapping windows and reruns after a partial failure never duplicate.

Dependabot alerts are taken while still open (an alert fixed or auto-dismissed within the window
needs no ticket). Repository advisories are taken only when they came in as a private
vulnerability report (``submission`` set), in any state.

The repository is public, so its workflow logs are too: nothing from a finding (package, summary,
GHSA id, or even which kind of finding it was) is ever printed, only counts and Jira keys.

Dedup relies on the Jira account seeing the issues it files: with ``JIRA_SECURITY_LEVEL_ID`` set,
that account must belong to the level.

    security_findings_jira.py --repo o/r --workflow file.yml --run-title TITLE
                              [--since ISO8601] [--lookback-hours 24] [--dry-run]

Reads ``GH_TOKEN`` (Dependabot alerts: read, Repository security advisories: read),
``ACTIONS_TOKEN`` (actions: read), ``JIRA_BASE_URL``, ``JIRA_USER_EMAIL``, ``JIRA_API_TOKEN``,
``JIRA_PROJECT_KEY``, ``JIRA_ISSUE_TYPE`` and optionally ``JIRA_SECURITY_LEVEL_ID``.
Exit 0 = done, 1 = failed (some issues may have been created; the next run picks up the rest),
2 = usage.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

GITHUB_API = "https://api.github.com"
ATTEMPTS = 3
JQL_BATCH = 50
SUMMARY_MAX = 250
TEXT_MAX = 10_000
COMMON_LABEL = "github-security-finding"
_NEXT = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
_IDEMPOTENT_POSTS = ("/rest/api/3/search/jql",)


class RequestFailed(Exception):
    """An API call did not succeed; the message never carries response content."""


# (method, url, json body or None) -> (parsed json, url of the next page or None)
Fetch = Callable[[str, str, "dict | None"], "tuple[Any, str | None]"]


@dataclass(frozen=True)
class Finding:
    label: str
    created_at: datetime
    summary: str
    description: dict


@dataclass(frozen=True)
class JiraTarget:
    project: str
    issue_type: str
    security_level_id: str


def _error_fields(err: urllib.error.HTTPError) -> str:
    """Names of the fields Jira rejected (its messages may quote finding content, the names cannot)."""
    try:
        fields = json.loads(err.read() or b"{}").get("errors") or {}
    except (ValueError, AttributeError):
        return ""
    return f" (rejected fields: {', '.join(sorted(fields))})" if isinstance(fields, dict) and fields else ""


def _retry_after(header: str | None, default: float) -> float:
    try:
        return min(max(float(header or ""), 1.0), 120.0)
    except ValueError:
        return default


def http_fetch(auth_header: str, user_agent: str = "hermes-security-findings-jira") -> Fetch:
    def fetch(method: str, url: str, body: dict | None) -> tuple[Any, str | None]:
        req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": auth_header, "Accept": "application/json",
                                              "Content-Type": "application/json", "User-Agent": user_agent,
                                              "X-GitHub-Api-Version": "2022-11-28"})
        # Creating an issue is not idempotent: after a 5xx or a lost response the issue may
        # exist, so only a 429 (rejected outright) is retried for it.
        idempotent = method == "GET" or url.endswith(_IDEMPOTENT_POSTS)
        last = ""
        for attempt in range(ATTEMPTS):
            wait = 5.0 * (attempt + 1)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
                    nxt = _NEXT.search(resp.headers.get("Link") or "")
                    return (json.loads(raw) if raw else {}), (nxt.group(1) if nxt else None)
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}{_error_fields(e)}"
                if e.code == 429:
                    wait = _retry_after(e.headers.get("Retry-After"), wait)
                elif e.code < 500 or not idempotent:
                    break
            # urllib lets errors raised while reading the response (RemoteDisconnected,
            # ConnectionResetError, IncompleteRead) through unwrapped.
            except (OSError, http.client.HTTPException) as e:
                last = type(e).__name__
                if not idempotent:
                    break
            if attempt + 1 < ATTEMPTS:
                time.sleep(wait)
        # Path only: query strings and bodies may name a package or advisory.
        raise RequestFailed(f"{method} {urllib.parse.urlsplit(url).path}: {last}")
    return fetch


def paginate(fetch: Fetch, url: str) -> Iterator[dict]:
    next_url: str | None = url
    while next_url:
        page, next_url = fetch("GET", next_url, None)
        yield from page if isinstance(page, list) else page.get("workflow_runs", [])


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def last_successful_run(fetch: Fetch, repo: str, workflow: str, run_title: str) -> datetime | None:
    """Start time of the newest successful run on main titled ``run_title`` (dry runs are titled differently)."""
    url = f"{GITHUB_API}/repos/{repo}/actions/workflows/{workflow}/runs?status=success&branch=main&per_page=100"
    for run in paginate(fetch, url):
        if run.get("display_title") == run_title:
            return parse_time(run.get("run_started_at") or run["created_at"])
    return None


def _adf(paragraphs: list[list[tuple[str, str | None]]]) -> dict:
    """Atlassian Document Format: each paragraph is a list of (text, link-or-None) runs."""
    content = []
    for runs in paragraphs:
        nodes = []
        for text, href in runs:
            if text:
                node: dict = {"type": "text", "text": text}
                if href:
                    node["marks"] = [{"type": "link", "attrs": {"href": href}}]
                nodes.append(node)
        if nodes:
            content.append({"type": "paragraph", "content": nodes})
    return {"type": "doc", "version": 1, "content": content}


def _clean(text: str) -> str:
    """One line: Jira rejects a summary containing a newline."""
    return " ".join(text.split())


def _text(text: str | None) -> list[list[tuple[str, str | None]]]:
    """Multi-line text as one ADF paragraph per line (a text node does not render newlines)."""
    capped = (text or "")[:TEXT_MAX]
    return [[(line, None)] for line in capped.splitlines() if line.strip()]


def _ids(identifiers: list[dict]) -> str:
    return ", ".join(i.get("value", "") for i in identifiers or [] if i.get("value"))


def dependabot_findings(fetch: Fetch, repo: str, since: datetime) -> list[Finding]:
    url = f"{GITHUB_API}/repos/{repo}/dependabot/alerts?state=open&sort=created&direction=desc&per_page=100"
    out = []
    for alert in paginate(fetch, url):
        created = parse_time(alert["created_at"])
        if created < since:
            break
        adv = alert.get("security_advisory") or {}
        vuln = alert.get("security_vulnerability") or {}
        dep = alert.get("dependency") or {}
        pkg = (vuln.get("package") or dep.get("package") or {})
        name, eco = pkg.get("name", "?"), pkg.get("ecosystem", "?")
        severity = vuln.get("severity") or adv.get("severity") or "unknown"
        patched = (vuln.get("first_patched_version") or {}).get("identifier") or "none"
        summary = _clean(f"[Dependabot][{severity}] {name} ({eco}): {adv.get('summary', '')}")
        description = _adf([
            [("Dependabot alert: ", None), (f"#{alert['number']}", alert.get("html_url"))],
            [(f"Package: {name} ({eco}), manifest {dep.get('manifest_path', '?')}, "
              f"scope {dep.get('scope', '?')}", None)],
            [(f"Severity: {severity}. Vulnerable: {vuln.get('vulnerable_version_range', '?')}. "
              f"First patched: {patched}.", None)],
            [(f"Advisory: {_ids(adv.get('identifiers', []))}", None)],
            [(adv.get("summary", ""), None)],
            *_text(adv.get("description")),
        ])
        out.append(Finding(f"{repo.split('/')[1]}-dependabot-{alert['number']}", created, summary[:SUMMARY_MAX], description))
    return out


def advisory_findings(fetch: Fetch, repo: str, since: datetime) -> list[Finding]:
    url = f"{GITHUB_API}/repos/{repo}/security-advisories?sort=created&direction=desc&per_page=100"
    out = []
    for adv in paginate(fetch, url):
        created = parse_time(adv["created_at"])
        if created < since:
            break
        if not adv.get("submission"):
            continue
        packages = ", ".join(
            f"{(v.get('package') or {}).get('name', '?')} ({(v.get('package') or {}).get('ecosystem', '?')}) "
            f"{v.get('vulnerable_version_range') or ''}".strip()
            for v in adv.get("vulnerabilities") or []) or "not specified"
        severity = adv.get("severity") or "unknown"
        reporter = next(((c.get("user") or {}).get("login") for c in adv.get("credits_detailed") or []
                         if c.get("type") == "reporter"), None) or (adv.get("author") or {}).get("login", "?")
        summary = _clean(f"[Security report][{severity}] {adv.get('summary', '')}")
        description = _adf([
            [("Privately reported security advisory: ", None), (adv["ghsa_id"], adv.get("html_url"))],
            [(f"State: {adv.get('state', '?')}. Severity: {severity}. "
              f"CVE: {adv.get('cve_id') or 'none'}. Reported by: {reporter}.", None)],
            [(f"Affected: {packages}", None)],
            [(adv.get("summary", ""), None)],
            *_text(adv.get("description")),
        ])
        out.append(Finding(adv["ghsa_id"], created, summary[:SUMMARY_MAX], description))
    return out


def existing_labels(jira: Fetch, base: str, project: str, labels: list[str]) -> set[str]:
    found: set[str] = set()
    wanted = {label.lower() for label in labels}
    for i in range(0, len(labels), JQL_BATCH):
        quoted = ", ".join(json.dumps(label) for label in labels[i:i + JQL_BATCH])
        body: dict = {"jql": f"project = {json.dumps(project)} AND labels in ({quoted})",
                      "fields": ["labels"], "maxResults": 100}
        while True:
            page, _ = jira("POST", f"{base}/rest/api/3/search/jql", body)
            for issue in page.get("issues", []):
                found |= {lb.lower() for lb in issue.get("fields", {}).get("labels", [])} & wanted
            token = page.get("nextPageToken")
            if not token:
                break
            body = {**body, "nextPageToken": token}
    return found


def create_issue(jira: Fetch, base: str, target: JiraTarget, finding: Finding) -> str:
    fields: dict = {
        "project": {"key": target.project},
        "issuetype": {"name": target.issue_type},
        "summary": finding.summary,
        "description": finding.description,
        "labels": [COMMON_LABEL, finding.label],
    }
    if target.security_level_id:
        fields["security"] = {"id": target.security_level_id}
    created, _ = jira("POST", f"{base}/rest/api/3/issue", {"fields": fields})
    return created["key"]


def sync(github: Fetch, jira: Fetch, *, repo: str, since: datetime, jira_base: str,
         target: JiraTarget, dry_run: bool) -> list[str]:
    findings = dependabot_findings(github, repo, since) + advisory_findings(github, repo, since)
    print(f"{len(findings)} finding(s) created since {since.isoformat()}")
    if not findings:
        return []
    known = existing_labels(jira, jira_base, target.project, [f.label for f in findings])
    new = sorted((f for f in findings if f.label.lower() not in known), key=lambda f: f.created_at)
    print(f"{len(findings) - len(new)} already in Jira, {len(new)} to create")
    if dry_run:
        return []
    keys = []
    for finding in new:
        key = create_issue(jira, jira_base, target, finding)
        print(f"created {key}")
        keys.append(key)
    return keys


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(f"error: {name} is not set", file=sys.stderr)
        raise SystemExit(2)
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--workflow", required=True, help="workflow file name, for finding the previous run")
    ap.add_argument("--run-title", required=True, help="run title of runs that move the window")
    ap.add_argument("--since", default="", help="ISO 8601 start of the window; overrides the previous run")
    ap.add_argument("--lookback-hours", type=float, default=24.0, help="window when there is no previous run")
    ap.add_argument("--dry-run", action="store_true", help="count findings, create nothing")
    args = ap.parse_args(argv)

    jira_base = _env("JIRA_BASE_URL").rstrip("/")
    basic = base64.b64encode(f"{_env('JIRA_USER_EMAIL')}:{_env('JIRA_API_TOKEN')}".encode()).decode()
    target = JiraTarget(_env("JIRA_PROJECT_KEY"), _env("JIRA_ISSUE_TYPE"),
                        os.environ.get("JIRA_SECURITY_LEVEL_ID", "").strip())
    github = http_fetch(f"Bearer {_env('GH_TOKEN')}")
    actions = http_fetch(f"Bearer {_env('ACTIONS_TOKEN')}")
    jira = http_fetch(f"Basic {basic}")
    try:
        since = parse_time(args.since) if args.since else None
    except ValueError as e:
        print(f"error: bad --since: {e}", file=sys.stderr)
        return 2
    try:
        if since is None:
            since = (last_successful_run(actions, args.repo, args.workflow, args.run_title)
                     or datetime.now(UTC) - timedelta(hours=args.lookback_hours))
        sync(github, jira, repo=args.repo, since=since, jira_base=jira_base, target=target, dry_run=args.dry_run)
    except RequestFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
