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


def _alert(number: int, created: str) -> dict:
    return {"number": number, "created_at": created, "html_url": f"https://gh/alerts/{number}",
            "dependency": {"package": {"name": f"secretpkg{number}", "ecosystem": "pip"}, "manifest_path": "uv.lock"},
            "security_vulnerability": {"severity": "high", "vulnerable_version_range": "< 2",
                                       "first_patched_version": {"identifier": "2.0"},
                                       "package": {"name": f"secretpkg{number}", "ecosystem": "pip"}},
            "security_advisory": {"summary": f"embargoed detail {number}", "identifiers": [{"value": "GHSA-x"}]}}


def _advisory(ghsa: str, created: str, reported: bool) -> dict:
    return {"ghsa_id": ghsa, "created_at": created, "summary": f"embargoed {ghsa}", "state": "triage",
            "severity": "critical", "html_url": f"https://gh/{ghsa}",
            "submission": {"accepted": False} if reported else None, "vulnerabilities": []}


# Newest first, as GitHub returns them with sort=created&direction=desc; split over two pages.
ALERTS = [[_alert(9, "2026-11-30T04:00:00Z"), _alert(8, "2026-11-29T06:00:00Z")],
          [_alert(7, "2026-11-29T05:30:00Z"), _alert(6, "2026-11-28T12:00:00Z")]]
ADVISORIES = [_advisory("GHSA-new1-rep0-rted", "2026-11-30T01:00:00Z", True),
              _advisory("GHSA-mntn-draf-t000", "2026-11-29T20:00:00Z", False),
              _advisory("GHSA-old0-rep0-rted", "2026-11-20T01:00:00Z", True)]


class FakeApis:
    def __init__(self, in_jira: set[str]):
        self.in_jira = in_jira
        self.created: list[dict] = []

    def github(self, method, url, body):
        if "/dependabot/alerts" in url:
            page = 1 if "after=p2" in url else 0
            return ALERTS[page], (url + "&after=p2" if page == 0 else None)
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


def _sync(apis: FakeApis, dry_run: bool = False) -> list[str]:
    return sfj.sync(apis.github, apis.jira, repo="o/hermes-agent", since=SINCE, jira_base=JIRA,
                    target=TARGET, dry_run=dry_run)


def test_only_new_findings_missing_from_jira_are_filed_oldest_first():
    apis = FakeApis(in_jira={"hermes-agent-dependabot-8"})
    keys = _sync(apis)
    assert keys == ["SEC-1", "SEC-2", "SEC-3"]
    # alert 6 and the old report predate the window; the maintainer draft was not a report;
    # alert 8 already has an issue.
    assert [f["labels"] for f in apis.created] == [
        [sfj.COMMON_LABEL, "hermes-agent-dependabot-7"],
        [sfj.COMMON_LABEL, "GHSA-new1-rep0-rted"],
        [sfj.COMMON_LABEL, "hermes-agent-dependabot-9"],
    ]
    assert all(f["project"] == {"key": "SEC"} and f["issuetype"] == {"name": "Bug"} for f in apis.created)


def test_rerun_over_the_same_window_files_nothing_twice():
    apis = FakeApis(in_jira=set())
    _sync(apis)
    rerun = FakeApis(in_jira={label for f in apis.created for label in f["labels"]})
    assert _sync(rerun) == [] and rerun.created == []


def test_dry_run_creates_nothing():
    apis = FakeApis(in_jira=set())
    assert _sync(apis, dry_run=True) == [] and apis.created == []


def test_logs_carry_no_finding_content(capsys):
    _sync(FakeApis(in_jira=set()))
    out = capsys.readouterr()
    logged = out.out + out.err
    assert "SEC-1" in logged
    for leak in ("secretpkg", "embargoed", "GHSA-", "dependabot-"):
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
