"""scripts/ci/security_findings_jira.py: which findings become Jira issues, from canned API answers."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import security_findings_jira as sfj

SINCE = datetime(2026, 11, 29, 5, 0, tzinfo=UTC)
JIRA = "https://jira.example"
TARGET = sfj.JiraTarget("SEC", "Bug", "")


def _alert(number: int, created: str, updated: str = "") -> dict:
    return {"number": number, "created_at": created, "updated_at": updated or created, "html_url": f"https://gh/alerts/{number}",
            "dependency": {"package": {"name": f"secretpkg{number}", "ecosystem": "pip"}, "manifest_path": "uv.lock"},
            "security_vulnerability": {"severity": "high", "vulnerable_version_range": "< 2",
                                       "first_patched_version": {"identifier": "2.0"},
                                       "package": {"name": f"secretpkg{number}", "ecosystem": "pip"}},
            "security_advisory": {"summary": f"embargoed detail {number}", "identifiers": [{"value": "GHSA-x"}]}}


def _advisory(ghsa: str, created: str, reported: bool) -> dict:
    return {"ghsa_id": ghsa, "created_at": created, "summary": f"embargoed {ghsa}", "state": "triage",
            "severity": "critical", "html_url": f"https://gh/{ghsa}",
            "submission": {"accepted": False} if reported else None, "vulnerabilities": []}


def _scan(number: int, created: str, tool: str = "CodeQL", updated: str = "") -> dict:
    return {"number": number, "created_at": created, "updated_at": updated or created,
            "tool": {"name": tool},
            "html_url": f"https://gh/code-scanning/{number}",
            "rule": {"id": "py/secretrule", "description": "embargoed rule", "severity": "error",
                     "security_severity_level": "high", "tags": ["security"]},
            "most_recent_instance": {"location": {"path": "secretdir/x.py", "start_line": 3},
                                     "message": {"text": "embargoed\nflow"}}}


# Most recently updated first, as GitHub returns alerts with sort=updated&direction=desc, split
# over two pages. Alert 5 and scan 28 are old but reopened (or reappeared) inside the window.
ALERTS = [[_alert(9, "2026-11-30T04:00:00Z"), _alert(8, "2026-11-29T06:00:00Z")],
          [_alert(7, "2026-11-29T05:30:00Z"), _alert(5, "2026-07-01T00:00:00Z", "2026-11-29T05:10:00Z"),
           _alert(6, "2026-11-28T12:00:00Z")]]
# OSV-Scanner uploads to code scanning too; it repeats Dependabot and is not filed.
SCANS = [[_scan(31, "2026-11-30T02:00:00Z", tool="osv-scanner"), _scan(30, "2026-11-29T12:00:00Z")],
         [_scan(28, "2026-05-01T00:00:00Z", updated="2026-11-29T07:00:00Z"),
          _scan(29, "2026-11-28T12:00:00Z")]]
ADVISORIES = [_advisory("GHSA-new1-rep0-rted", "2026-11-30T01:00:00Z", True),
              _advisory("GHSA-mntn-draf-t000", "2026-11-29T20:00:00Z", False),
              _advisory("GHSA-old0-rep0-rted", "2026-11-20T01:00:00Z", True)]


class FakeApis:
    def __init__(self, in_jira: set[str], unreadable: str = ""):
        self.in_jira = in_jira
        self.unreadable = unreadable  # a source answering 403 (permission not granted yet)
        self.created: list[dict] = []

    def github(self, method, url, body):
        if self.unreadable and self.unreadable in url:
            raise sfj.RequestFailed("GET x: HTTP 403")
        for path, pages in (("/dependabot/alerts", ALERTS), ("/code-scanning/alerts", SCANS)):
            if path in url:
                page = 1 if "after=p2" in url else 0
                return pages[page], (url + "&after=p2" if page == 0 else None)
        if "/security-advisories" in url:
            return ADVISORIES, None
        raise AssertionError(url)

    def jira(self, method, url, body):
        if url == f"{JIRA}/rest/api/3/search/jql":
            hits = [label for label in self.in_jira if f'"{label}"' in body["jql"]]
            return {"issues": [{"fields": {"labels": [label, sfj.COMMON_LABEL]}} for label in hits]}, None
        if url == f"{JIRA}/rest/api/3/issue":
            self.created.append(body["fields"])
            return {"key": f"SEC-{len(self.created)}"}, None
        raise AssertionError(url)


def _sync(apis: FakeApis, dry_run: bool = False, max_new: int = 50) -> tuple[list[str], int]:
    return sfj.sync(apis.github, apis.jira, repo="o/hermes-agent", since=SINCE, jira_base=JIRA,
                    target=TARGET, dry_run=dry_run, max_new=max_new)


def test_only_new_findings_missing_from_jira_are_filed_oldest_first():
    apis = FakeApis(in_jira={"hermes-agent-dependabot-8"})
    assert _sync(apis) == (["SEC-1", "SEC-2", "SEC-3", "SEC-4", "SEC-5", "SEC-6"], 0)
    # alert 6, scan 29 and the old report predate the window; the maintainer draft was not a
    # report; alert 8 already has an issue; OSV-Scanner's alert 31 is not filed.
    assert [f["labels"] for f in apis.created] == [
        [sfj.COMMON_LABEL, "hermes-agent-dependabot-5"],
        [sfj.COMMON_LABEL, "hermes-agent-dependabot-7"],
        [sfj.COMMON_LABEL, "hermes-agent-codeql-28"],
        [sfj.COMMON_LABEL, "hermes-agent-codeql-30"],
        [sfj.COMMON_LABEL, "GHSA-new1-rep0-rted"],
        [sfj.COMMON_LABEL, "hermes-agent-dependabot-9"],
    ]
    assert all(f["project"] == {"key": "SEC"} and f["issuetype"] == {"name": "Bug"} for f in apis.created)


def test_rerun_over_the_same_window_files_nothing_twice():
    apis = FakeApis(in_jira=set())
    _sync(apis)
    rerun = FakeApis(in_jira={label for f in apis.created for label in f["labels"]})
    assert _sync(rerun) == ([], 0) and rerun.created == []


def test_dry_run_creates_nothing():
    apis = FakeApis(in_jira=set())
    assert _sync(apis, dry_run=True) == ([], 0) and apis.created == []


def test_more_new_findings_than_the_cap_files_none_and_fails():
    apis = FakeApis(in_jira=set())
    assert _sync(apis, max_new=5) == ([], 1) and apis.created == []
    assert _sync(apis, max_new=0)[0]  # 0 = no cap


def test_an_unreadable_source_stops_no_other():
    apis = FakeApis(in_jira=set(), unreadable="/code-scanning/")
    keys, problems = _sync(apis)
    assert problems == 1 and len(keys) == 5
    assert not any("codeql" in label for f in apis.created for label in f["labels"])


def test_logs_carry_no_finding_content(capsys):
    _sync(FakeApis(in_jira=set()))
    out = capsys.readouterr()
    logged = out.out + out.err
    assert "SEC-1" in logged
    for leak in ("secretpkg", "embargoed", "secretrule", "secretdir", "GHSA-", "dependabot-",
                 "codeql-"):
        assert leak not in logged


def test_window_starts_at_the_last_successful_non_dry_run():
    runs = {"workflow_runs": [
        {"display_title": "Nightly (dry run)", "run_started_at": "2026-11-30T05:00:00Z"},
        {"display_title": "Nightly", "run_started_at": "2026-11-29T05:23:10Z"},
    ]}
    since = sfj.last_successful_run(lambda *_: (runs, None), "o/r", "wf.yml", "Nightly")
    assert since == datetime(2026, 11, 29, 5, 23, 10, tzinfo=UTC)
    assert sfj.last_successful_run(lambda *_: ({"workflow_runs": []}, None), "o/r", "wf.yml", "Nightly") is None


def test_multiline_advisory_text_becomes_one_line_summary_and_separate_paragraphs():
    adv = _advisory("GHSA-mult-ilin-e000", "2026-11-30T01:00:00Z", True)
    adv["summary"] = "line one\nline two"
    adv["description"] = "first\n\nsecond\nthird"
    [finding] = sfj.advisory_findings(lambda *_: ([adv], None), "o/r", SINCE)
    assert "\n" not in finding.summary
    texts = [n["text"] for para in finding.description["content"] for n in para["content"]]
    assert {"first", "second", "third"} <= set(texts)


class _Resp(io.BytesIO):
    headers: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code: int, body: dict, headers: dict | None = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://jira.example/rest/api/3/issue", code, "x",
                                  headers or {}, io.BytesIO(json.dumps(body).encode()))


@pytest.fixture
def replies(monkeypatch):
    """Queue urlopen outcomes (exception or JSON body); returns the list of calls made."""
    queue: list = []
    calls: list = []

    def urlopen(req, timeout):
        calls.append(req.get_method())
        outcome = queue.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return _Resp(json.dumps(outcome).encode())

    monkeypatch.setattr(sfj.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sfj.time, "sleep", lambda s: None)
    return queue, calls


def test_issue_create_is_retried_on_429_but_not_after_a_server_error(replies):
    queue, calls = replies
    fetch = sfj.http_fetch("Basic x")
    queue += [_http_error(429, {}, {"Retry-After": "2"}), {"key": "SEC-1"}]
    assert fetch("POST", f"{JIRA}/rest/api/3/issue", {})[0] == {"key": "SEC-1"}
    queue += [_http_error(502, {}), {"key": "SEC-2"}]
    with pytest.raises(sfj.RequestFailed):
        fetch("POST", f"{JIRA}/rest/api/3/issue", {})
    assert len(calls) == 3


def test_reads_survive_a_dropped_connection(replies):
    queue, _ = replies
    queue += [ConnectionResetError("reset"), [{"ok": 1}]]
    assert sfj.http_fetch("Bearer x")("GET", "https://api.github.com/x", None)[0] == [{"ok": 1}]


def test_jira_rejections_report_field_names_not_messages(replies):
    queue, _ = replies
    queue.append(_http_error(400, {"errorMessages": ["embargoed secretpkg"],
                                   "errors": {"summary": "embargoed secretpkg too long"}}))
    with pytest.raises(sfj.RequestFailed) as err:
        sfj.http_fetch("Basic x")("POST", f"{JIRA}/rest/api/3/issue", {})
    assert "summary" in str(err.value) and "embargoed" not in str(err.value)


@pytest.mark.parametrize(("problems", "code"), [(0, 0), (1, 1)])
def test_a_run_with_problems_exits_nonzero_so_the_window_does_not_move(monkeypatch, problems, code):
    for name in ("JIRA_BASE_URL", "JIRA_USER_EMAIL", "JIRA_API_TOKEN", "JIRA_PROJECT_KEY",
                 "JIRA_ISSUE_TYPE", "GH_TOKEN", "ACTIONS_TOKEN"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setattr(sfj, "sync", lambda *a, **k: ([], problems))
    argv = ["--repo", "o/r", "--workflow", "w.yml", "--run-title", "t", "--since", "2026-11-29T00:00:00Z"]
    assert sfj.main(argv) == code
