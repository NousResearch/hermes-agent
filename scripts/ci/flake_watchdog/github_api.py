"""GitHub Actions artifact collection and authenticated rolling-issue management."""

from __future__ import annotations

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
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from scripts.ci.flake_watchdog.models import (
    API_BASE,
    ARTIFACT_PREFIX,
    CollectionResult,
    DEFAULT_ALLOWED_AUTHORS,
    DEFAULT_DAYS,
    DEFAULT_MAX_RUNS,
    DEFAULT_WORKFLOWS,
    FlakeReport,
    ISSUE_MARKER,
    ISSUE_TITLE,
    ISSUE_TITLE_PREFIX,
    TestObservation,
    UPLOAD_STEP_RE,
)
from scripts.ci.flake_watchdog.parsers import parse_artifact_zip_result

_RETRY_STATUSES = {403, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 4
_MAX_RETRY_WAIT_S = 60.0
_MAX_ARTIFACT_BYTES = 25 * 1024 * 1024
_GH_TIMEOUT_S = 120
_MAX_RUN_PAGES = 20
_MAX_ARTIFACT_PAGES = 20
_JOBS_PER_PAGE = 50  # GitHub answers 502 to 100 jobs of a release run, however often it is asked.
_MAX_ISSUE_PAGES = 50


def _retry_wait_s(headers: Any, attempt: int) -> float:
    retry_after = (headers.get("Retry-After") or "").strip() if headers else ""
    if retry_after.isascii() and retry_after.isdecimal():
        return min(float(retry_after), _MAX_RETRY_WAIT_S)
    reset = (headers.get("X-RateLimit-Reset") or "").strip() if headers else ""
    remaining = (headers.get("X-RateLimit-Remaining") or "").strip() if headers else ""
    if remaining == "0" and reset.isascii() and reset.isdecimal():
        return min(max(float(reset) - time.time(), 1.0), _MAX_RETRY_WAIT_S)
    return min(2.0**attempt * 2.0, _MAX_RETRY_WAIT_S)


def _urlopen_bytes(req: urllib.request.Request, *, timeout: float = 30.0) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(_MAX_ARTIFACT_BYTES + 1)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS:
                break
            time.sleep(_retry_wait_s(exc.headers, attempt))
        except (OSError, http.client.HTTPException) as exc:  # also a body that stalls or is cut off
            last_err = exc
            if attempt == _MAX_ATTEMPTS:
                break
            time.sleep(_retry_wait_s(None, attempt))
    raise RuntimeError(f"GitHub API request failed for {req.full_url}: {last_err}")


def _api_get_json(path: str, token: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{API_BASE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "hermes-flake-watchdog",
        },
    )
    raw = _urlopen_bytes(req)
    try:
        parsed = json.loads(raw.decode("utf-8-sig"))
    except ValueError as exc:
        raise RuntimeError(f"GitHub API answered {url} with something other than JSON: {exc}") from exc
    return parsed if isinstance(parsed, dict) else {}


def _download_artifact_zip(download_url: str, token: str) -> bytes:
    req = urllib.request.Request(
        download_url,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "hermes-flake-watchdog",
        },
    )
    # Never leak the GitHub token across the signed blob redirect.
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    blob = _urlopen_bytes(req, timeout=60.0)
    if len(blob) > _MAX_ARTIFACT_BYTES:
        raise RuntimeError(f"artifact exceeded {_MAX_ARTIFACT_BYTES} byte limit")
    return blob


def _has_more_pages(batch_len: int, per_page: int, raw_seen: int, total_count: Any) -> bool:
    if batch_len == 0:
        return False
    if isinstance(total_count, int) and not isinstance(total_count, bool):
        return raw_seen < total_count  # known size: an exactly full last page ends the walk
    return batch_len >= per_page


def _run_in_scope(run: dict[str, Any], *, branch: str, cutoff_iso: str) -> bool:
    if run.get("status") != "completed":
        return False
    if run.get("conclusion") == "cancelled":
        return False
    created = str(run.get("created_at") or "")
    if created and created < cutoff_iso:
        return False
    event = str(run.get("event") or "")
    if event in ("pull_request", "pull_request_target"):
        return False
    head_branch = str(run.get("head_branch") or "")
    return not branch or head_branch == branch


def _list_workflow_runs(
    *,
    repo: str,
    workflow: str,
    token: str,
    branch: str,
    cutoff_iso: str,
    max_runs: int,
    per_page: int,
    api_get: Callable[[str, str, dict[str, Any] | None], dict[str, Any]],
) -> list[dict[str, Any]]:
    path = f"/repos/{repo}/actions/workflows/{urllib.parse.quote(workflow, safe='')}/runs"
    selected: list[dict[str, Any]] = []
    raw_seen = 0
    for page in range(1, _MAX_RUN_PAGES + 1):
        params: dict[str, Any] = {
            "per_page": per_page,
            "page": page,
            "status": "completed",
            "created": f">={cutoff_iso}",
        }
        if branch:
            params["branch"] = branch
        payload = api_get(path, token, params)
        batch = [r for r in (payload.get("workflow_runs") or []) if isinstance(r, dict)]
        if not batch:
            break
        raw_seen += len(batch)
        reached_cutoff = False
        for run in batch:
            created = str(run.get("created_at") or "")
            if created and created < cutoff_iso:
                reached_cutoff = True
                break
            if _run_in_scope(run, branch=branch, cutoff_iso=cutoff_iso):
                selected.append(run)
                if len(selected) >= max_runs:
                    return selected
        if reached_cutoff or not _has_more_pages(
            len(batch), per_page, raw_seen, payload.get("total_count")
        ):
            break
    return selected


def _list_run_items(
    kind: Literal["artifacts", "jobs"],
    *,
    repo: str,
    run_id: str,
    token: str,
    per_page: int,
    api_get: Callable[[str, str, dict[str, Any] | None], dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """The run's artifacts or jobs, and whether the page bound cut the listing short."""
    path = f"/repos/{repo}/actions/runs/{run_id}/{kind}"
    collected: list[dict[str, Any]] = []
    raw_seen = 0
    for page in range(1, _MAX_ARTIFACT_PAGES + 1):
        payload = api_get(path, token, {"per_page": per_page, "page": page})
        batch = [a for a in (payload.get(kind) or []) if isinstance(a, dict)]
        if not batch:
            break
        raw_seen += len(batch)
        collected.extend(batch)
        if not _has_more_pages(len(batch), per_page, raw_seen, payload.get("total_count")):
            break
    else:
        return collected, True
    return collected, False


def _reports_due(jobs: Iterable[dict[str, Any]]) -> int:
    """How many upload steps ran: each owes one artifact with a blocking report, and stays green without it."""
    return sum(
        bool(UPLOAD_STEP_RE.match(str(step.get("name") or ""))) and step.get("conclusion") in ("success", "failure")
        for job in jobs
        for step in job.get("steps") or []
    )


def collect_github_observations(
    *,
    repo: str,
    token: str,
    workflows: Sequence[str] = DEFAULT_WORKFLOWS,
    branch: str = "main",
    days: int = DEFAULT_DAYS,
    max_runs_per_workflow: int = DEFAULT_MAX_RUNS,
    per_page: int = 100,
    now: datetime | None = None,
    api_get: Callable[[str, str, dict[str, Any] | None], dict[str, Any]] = _api_get_json,
    download_zip: Callable[[str, str], bytes] = _download_artifact_zip,
) -> CollectionResult:
    """Collect ``flake-report-*`` artifacts across recent main/canary/release runs."""
    ref_now = now if now is not None else datetime.now(UTC)
    cutoff_iso = (ref_now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    observations: list[TestObservation] = []
    seen_run_ids: set[str] = set()
    artifacts_matched = 0
    reports_parsed = 0
    failures = 0

    for workflow in workflows:
        runs = _list_workflow_runs(
            repo=repo,
            workflow=workflow,
            token=token,
            branch=branch,
            cutoff_iso=cutoff_iso,
            max_runs=max_runs_per_workflow,
            per_page=per_page,
            api_get=api_get,
        )
        for run in runs:
            run_id = str(run.get("id") or "")
            if not run_id or run_id in seen_run_ids:
                continue
            seen_run_ids.add(run_id)
            timestamp = str(run.get("created_at") or "")
            head_sha = str(run.get("head_sha") or "")

            try:
                artifacts, truncated = _list_run_items(
                    "artifacts", repo=repo, run_id=run_id, token=token, per_page=per_page, api_get=api_get
                )
                jobs, jobs_truncated = _list_run_items(
                    "jobs", repo=repo, run_id=run_id, token=token, per_page=min(per_page, _JOBS_PER_PAGE),
                    api_get=api_get,
                )
            except RuntimeError as exc:
                failures += 1
                print(f"::warning::skipping run {run_id}: {exc}", file=sys.stderr)
                continue
            if truncated or jobs_truncated:
                # Reports past the bound are unseen, so this run cannot prove anything recovered.
                failures += 1
                print(f"::warning::run {run_id} has more artifacts or jobs than the page bound; listing truncated",
                      file=sys.stderr)
            reports = [
                art for art in artifacts
                if str(art.get("name") or "").startswith(ARTIFACT_PREFIX) and not art.get("expired")
            ]
            missing = _reports_due(jobs) - len(reports)
            if missing > 0:
                failures += missing
                print(f"::warning::run {run_id}: {missing} test report(s) were not uploaded", file=sys.stderr)
            for art in reports:
                name = str(art.get("name") or "")
                download_url = str(art.get("archive_download_url") or "")
                artifacts_matched += 1
                try:
                    blob = download_zip(download_url, token)
                except RuntimeError as exc:
                    failures += 1
                    print(
                        f"::warning::skipping artifact {name} (run {run_id}): {exc}",
                        file=sys.stderr,
                    )
                    continue
                # A release dispatch tests an admitted commit, which the artifact names, not the run's own.
                tested = re.search(r"[0-9a-f]{40}", name)
                parsed = parse_artifact_zip_result(
                    blob, run_id=run_id, timestamp=timestamp, head_sha=tested[0] if tested else head_sha
                )
                if parsed.blocking_reports == 0 and parsed.failures == 0:
                    # The observation pass alone, or nothing, is missing data, not a clean lane.
                    failures += 1
                    print(f"::warning::artifact {name} (run {run_id}) holds no blocking report", file=sys.stderr)
                observations.extend(replace(obs, lane=name) for obs in parsed.observations)
                reports_parsed += parsed.reports_parsed
                failures += parsed.failures

    return CollectionResult(
        observations=tuple(observations),
        runs_inspected=len(seen_run_ids),
        artifacts_matched=artifacts_matched,
        reports_parsed=reports_parsed,
        failures=failures,
    )


# ── Rolling GitHub maintenance issue ────────────────────────────────────────


def _normalized_authors(allowed_authors: Iterable[str]) -> frozenset[str]:
    authors = frozenset(a.strip().lower() for a in allowed_authors if a and a.strip())
    if not authors:
        raise ValueError("allowed_authors must contain at least one GitHub login")
    return authors


def is_owned_rolling_issue(
    issue: object,
    *,
    allowed_authors: Iterable[str] = DEFAULT_ALLOWED_AUTHORS,
) -> bool:
    """Verify bot ownership, non-PR kind, title prefix, and hidden body marker."""
    if not isinstance(issue, dict) or "pull_request" in issue:
        return False
    number = issue.get("number")
    if isinstance(number, bool) or not isinstance(number, int):
        return False
    user = issue.get("user")
    login = str(user.get("login") or "").strip().lower() if isinstance(user, dict) else ""
    if login not in _normalized_authors(allowed_authors):
        return False
    title = str(issue.get("title") or "")
    body = str(issue.get("body") or "")
    return title.startswith(ISSUE_TITLE_PREFIX) and ISSUE_MARKER in body


def find_rolling_issue(
    issues: Sequence[dict[str, Any]],
    *,
    allowed_authors: Iterable[str] = DEFAULT_ALLOWED_AUTHORS,
) -> int | None:
    """Newest open bot-owned rolling issue carrying ``ISSUE_MARKER``."""
    allowed = _normalized_authors(allowed_authors)
    matching = [
        issue
        for issue in issues
        if is_owned_rolling_issue(issue, allowed_authors=allowed)
    ]
    if not matching:
        return None
    matching.sort(
        key=lambda item: (str(item.get("created_at") or ""), int(item["number"])),
        reverse=True,
    )
    return int(matching[0]["number"])


def plan_issue_action(
    open_issues: Sequence[dict[str, Any]],
    report: FlakeReport,
    *,
    allowed_authors: Iterable[str] = DEFAULT_ALLOWED_AUTHORS,
) -> tuple[Literal["create", "update", "close", "noop"], int | None]:
    """Decide whether to create, update, close, or leave the rolling issue unchanged."""
    existing = find_rolling_issue(open_issues, allowed_authors=allowed_authors)
    if report.needs_attention:
        return ("update", existing) if existing is not None else ("create", None)
    if existing is not None:
        return ("close", existing) if report.can_close_existing else ("noop", existing)
    return ("noop", None)


def _gh_api(*args: str, body: dict[str, Any] | None = None) -> Any:
    cmd = [os.environ.get("FLAKE_WATCHDOG_GH", "gh"), "api", *args]
    if body is not None:
        cmd += ["--input", "-"]
    proc = subprocess.run(
        cmd,
        input=json.dumps(body).encode("utf-8") if body is not None else None,
        capture_output=True,
        timeout=_GH_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip()[:300])
    return json.loads(proc.stdout.decode("utf-8-sig")) if proc.stdout.strip() else None


def list_open_rolling_issues(
    *,
    repo: str,
    allowed_authors: Iterable[str] = DEFAULT_ALLOWED_AUTHORS,
    gh_api: Callable[..., Any] = _gh_api,
    per_page: int = 100,
) -> list[dict[str, Any]]:
    """Paginate open issues authored by allowed bot logins to locate any rolling report."""
    allowed = _normalized_authors(allowed_authors)
    found: list[dict[str, Any]] = []
    seen_numbers: set[int] = set()
    for author in sorted(allowed):
        for page in range(1, _MAX_ISSUE_PAGES + 1):
            query = urllib.parse.urlencode(
                {"state": "open", "creator": author, "per_page": per_page, "page": page}
            )
            batch = gh_api(f"repos/{repo}/issues?{query}") or []
            if not isinstance(batch, list) or not batch:
                break
            for item in batch:
                if is_owned_rolling_issue(item, allowed_authors=allowed):
                    num = int(item["number"])
                    if num not in seen_numbers:
                        seen_numbers.add(num)
                        found.append(item)
            if len(batch) < per_page:
                break
    return found


def sync_rolling_issue(
    *,
    repo: str,
    report: FlakeReport,
    body: str,
    dry_run: bool = False,
    allowed_authors: Iterable[str] = DEFAULT_ALLOWED_AUTHORS,
    gh_api: Callable[..., Any] = _gh_api,
    per_page: int = 100,
) -> tuple[str, int | None]:
    """Create, update in-place, close, or leave unchanged the single rolling issue."""
    open_issues = list_open_rolling_issues(
        repo=repo, allowed_authors=allowed_authors, gh_api=gh_api, per_page=per_page
    )
    action, number = plan_issue_action(open_issues, report, allowed_authors=allowed_authors)
    if dry_run or action == "noop":
        return action, number
    if action == "create":
        created = gh_api(
            f"repos/{repo}/issues",
            "-X",
            "POST",
            body={"title": ISSUE_TITLE, "body": body},
        )
        return action, int(created["number"]) if isinstance(created, dict) and "number" in created else None
    if action == "update":
        assert number is not None
        gh_api(
            f"repos/{repo}/issues/{number}",
            "-X",
            "PATCH",
            body={"title": ISSUE_TITLE, "body": body},
        )
        return action, number
    assert number is not None
    gh_api(
        f"repos/{repo}/issues/{number}",
        "-X",
        "PATCH",
        body={"title": ISSUE_TITLE, "body": body, "state": "closed"},
    )
    return action, number
