"""release_security_jira.py and its workflow: which tracked issues a published release closes.

The git side runs against a real throwaway repository; GitHub and Jira are canned.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import urllib.error
from functools import cache
from pathlib import Path

import pytest

from tests.ci import _gha_expr as gha

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import release_security_jira as rsj

GH = "https://api.github.com/repos/o/hermes-agent"
JIRA = "https://jira.example"
REPORTED = "GHSA-2222-3333-4444"   # fixed on main for v1.1.0, cherry-picked into v1.0.1
REVERTED = "GHSA-8888-9999-cccc"   # its fix was reverted before v1.1.0
CVE_ONLY = "GHSA-ffff-gggg-hhhh"   # CVE-2026-1234; a commit names CVE-2026-12345
PUBLISHED = "GHSA-jjjj-mmmm-pppp"  # published, patched ">= 1.0.5, 1.1.0", no commit names it
PATCH_GAP = "GHSA-qqqq-rrrr-vvvv"  # published, patched ">= 1.0.5, 1.1.2": no release has it
TRIAGE = "GHSA-wwww-xxxx-2222"     # a reporter's own patched version: not evidence
OTHER_PKG = "GHSA-3333-4444-5555"  # published, but the patched versions are another package's
FOREIGN = "GHSA-cccc-cccc-cccc"    # another repo's advisory in the same Jira project

# The user's git config (commit signing, hooks) stays out of the throwaway repository.
_GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t"}


def _git(repo: Path, *argv: str, when: str = "") -> str:
    env = {**_GIT_ENV, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when} if when else _GIT_ENV
    return subprocess.run(["git", *argv], cwd=repo, check=True, capture_output=True, text=True,
                          env=env).stdout


def _commit(repo: Path, when: str, message: str, lock: str | None = None) -> None:
    if lock is not None:
        (repo / "uv.lock").write_text(lock)
    (repo / "notes.txt").write_text(message)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message, when=when)


@pytest.fixture
def git(tmp_path):
    """main: v1.0.0 .. v1.1.0 .. v1.2.0, plus v1.0.1 on release/1.0 with a cherry-picked fix."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "2026-01-01T00:00:00Z", "initial", lock="x==1")
    _git(tmp_path, "tag", "v1.0.0")
    _commit(tmp_path, "2026-01-02T00:00:00Z", "bump x", lock="x==2")
    _commit(tmp_path, "2026-01-03T00:00:00Z", f"fix: sandbox escape ({REPORTED.lower()})")
    _commit(tmp_path, "2026-01-03T06:00:00Z", "fix: CVE-2026-12345 in the parser")
    _commit(tmp_path, "2026-01-03T09:00:00Z", f"fix: path traversal ({REVERTED})")
    _git(tmp_path, "revert", "--no-edit", "HEAD", when="2026-01-03T10:00:00Z")
    _git(tmp_path, "tag", "v1.1.0")
    _commit(tmp_path, "2026-01-05T00:00:00Z", "bump y", lock="x==2\ny==3")
    _git(tmp_path, "tag", "v1.2.0")
    _git(tmp_path, "tag", "v2026.9.24")  # legacy CalVer label: never a release here
    _git(tmp_path, "checkout", "-q", "-b", "release/1.0", "v1.0.0")
    _commit(tmp_path, "2026-01-04T00:00:00Z", f"fix: sandbox escape, backport of {REPORTED}")
    _git(tmp_path, "tag", "v1.0.1")
    _git(tmp_path, "checkout", "-q", "main")
    # Run from a subdirectory: manifest paths are repository-relative wherever the script runs.
    (tmp_path / "scripts").mkdir()
    return lambda argv: _git(tmp_path / "scripts", *argv)


def _alert(number: int, state: str, fixed_at: str | None) -> dict:
    return {"number": number, "state": state, "fixed_at": fixed_at,
            "dependency": {"manifest_path": "uv.lock", "package": {"name": "secretpkg"}}}


def _advisory(ghsa: str, state: str = "closed", patched: str = "", package: str = "hermes-agent",
              cve: str | None = None) -> dict:
    return {"ghsa_id": ghsa, "cve_id": cve, "state": state, "vulnerabilities": [
        {"package": {"ecosystem": "pip", "name": package}, "patched_versions": patched}]}


def _release(tag: str, draft: bool = False, prerelease: bool = False) -> dict:
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease,
            "html_url": f"https://gh/{tag}"}


class FakeGitHub:
    def __init__(self, v120_published: bool = False, failing: frozenset[str] = frozenset()):
        self.failing = failing  # URLs answering 502
        self.data = {
            f"{GH}/releases?per_page=100": [
                _release("v2026.9.24"), _release("v1.2.0", draft=not v120_published),
                _release("canary.20260104T000000Z-v1.1.0", prerelease=True),
                _release("v1.1.0"), _release("v1.0.1"), _release("v1.0.0")],
            f"{GH}/dependabot/alerts/1": _alert(1, "fixed", "2026-01-02T00:05:00Z"),
            f"{GH}/dependabot/alerts/2": _alert(2, "fixed", "2026-01-05T00:05:00Z"),
            f"{GH}/dependabot/alerts/3": _alert(3, "open", "2026-01-02T00:05:00Z"),  # reopened
            **{f"{GH}/security-advisories/{a['ghsa_id']}": a for a in (
                _advisory(REPORTED), _advisory(REVERTED), _advisory(CVE_ONLY, cve="CVE-2026-1234"),
                _advisory(PUBLISHED, "published", ">= 1.0.5, 1.1.0"),
                _advisory(PATCH_GAP, "published", ">= 1.0.5, 1.1.2"),
                _advisory(TRIAGE, "triage", "1.1.0"),
                _advisory(OTHER_PKG, "published", "1.0.0", package="urllib3"))},
        }

    def __call__(self, method, url, body):
        if url in self.failing:
            raise rsj.RequestFailed("GET x: HTTP 502", 502)
        if url not in self.data:
            raise rsj.RequestFailed("GET x: HTTP 404", 404)
        return self.data[url], None


class FakeJira:
    def __init__(self, stuck: frozenset[str] = frozenset(), refusing: frozenset[str] = frozenset()):
        labels = {"SEC-1": ["hermes-agent-dependabot-1"], "SEC-2": ["hermes-agent-dependabot-2"],
                  "SEC-3": ["hermes-agent-dependabot-3"], "SEC-5": [REPORTED],
                  "SEC-6": [PUBLISHED], "SEC-7": [REVERTED], "SEC-8": [FOREIGN],
                  "SEC-9": ["other-repo-dependabot-1"], "SEC-10": [CVE_ONLY],
                  "SEC-11": [PATCH_GAP], "SEC-12": [TRIAGE], "SEC-13": [OTHER_PKG]}
        self.open = {key: [rsj.COMMON_LABEL, *value] for key, value in labels.items()}
        self.stuck = stuck        # no done transition offered
        self.refusing = refusing  # the transition request is rejected (e.g. resolution not on screen)
        self.comments: dict[str, list[str]] = {}
        self.transitions: dict[str, str] = {}

    def __call__(self, method, url, body):
        if url == f"{JIRA}/rest/api/3/search/jql":
            assert "statusCategory != Done" in body["jql"]
            return {"issues": [{"key": k, "fields": {"labels": v}} for k, v in self.open.items()]}, None
        key = url.split("/issue/")[1].split("/")[0]
        if method == "GET" and url.endswith("/transitions"):
            done = [] if key in self.stuck else [
                {"id": "31", "name": "Done", "to": {"statusCategory": {"key": "done"}}}]
            return {"transitions": [
                {"id": "11", "name": "Start", "to": {"statusCategory": {"key": "indeterminate"}}},
                *done]}, None
        if method == "POST" and url.endswith("/transitions"):
            if key in self.refusing:
                raise rsj.RequestFailed("POST x: HTTP 400 (rejected fields: resolution)", 400)
            for comment in body.get("update", {}).get("comment", []):
                self.comments.setdefault(key, []).append(json.dumps(comment["add"]["body"]))
            self.transitions[key] = body["transition"]["id"]
            self.open.pop(key)
            return {}, None
        raise AssertionError(url)


def _run(git, jira, github=None, dry_run=False):
    return rsj.run(github or FakeGitHub(), jira, git, repo="o/hermes-agent", main_ref="main",
                   jira_base=JIRA, project="SEC", transition="", resolution="", dry_run=dry_run)


def _released_in(jira: FakeJira) -> dict[str, str]:
    return {key: re.search(r"Fixed in (v[\d.]+)", c[0])[1] for key, c in jira.comments.items()}


def test_closes_each_fixed_finding_citing_the_first_published_release_with_the_fix(git):
    jira = FakeJira()
    assert _run(git, jira) == (["SEC-1", "SEC-5", "SEC-6"], 0)
    # REPORTED's backport shipped in v1.0.1 before main's fix shipped in v1.1.0.
    assert _released_in(jira) == {"SEC-1": "v1.1.0", "SEC-5": "v1.0.1", "SEC-6": "v1.1.0"}
    assert jira.transitions == {"SEC-1": "31", "SEC-5": "31", "SEC-6": "31"}


def test_a_release_published_later_closes_its_fixes_on_the_next_run(git):
    jira = FakeJira()
    _run(git, jira)  # v1.2.0 is still a draft (green but unpublished)
    assert "SEC-2" in jira.open
    assert _run(git, jira, FakeGitHub(v120_published=True)) == (["SEC-2"], 0)
    assert _released_in(jira)["SEC-2"] == "v1.2.0"
    # A fix shipped by several releases is credited to the first one.
    fresh = FakeJira()
    _run(git, fresh, FakeGitHub(v120_published=True))
    assert _released_in(fresh)["SEC-1"] == "v1.1.0"


def test_rerun_and_dry_run_change_nothing_more(git):
    jira = FakeJira()
    _run(git, jira)
    comments = {k: list(v) for k, v in jira.comments.items()}
    assert _run(git, jira) == ([], 0)
    assert jira.comments == comments
    fresh = FakeJira()
    assert _run(git, fresh, dry_run=True) == ([], 0)
    assert not fresh.comments and not fresh.transitions


@pytest.mark.parametrize("why", ["stuck", "refusing"])
def test_an_issue_that_cannot_close_gets_no_comment_and_blocks_no_other(git, why):
    jira = FakeJira(**{why: frozenset({"SEC-1"})})
    assert _run(git, jira) == (["SEC-5", "SEC-6"], 1)
    _run(git, jira)
    assert "SEC-1" not in jira.comments and "SEC-1" in jira.open


def test_a_failed_lookup_blocks_no_other_issue(git):
    jira = FakeJira()
    assert _run(git, jira, FakeGitHub(failing=frozenset({f"{GH}/dependabot/alerts/1"}))) == (
        ["SEC-5", "SEC-6"], 1)


def test_logs_carry_only_counts_versions_and_jira_keys(git, capsys):
    _run(git, FakeJira(stuck=frozenset({"SEC-1"})))
    _run(git, FakeJira(), FakeGitHub(failing=frozenset({f"{GH}/security-advisories/{REPORTED}"})))
    _run(git, FakeJira(), dry_run=True)
    out = capsys.readouterr()
    lines = (out.out + out.err).splitlines()
    assert "closed SEC-5 (v1.0.1)" in lines
    allowed = re.compile(r"newest release v[\d.]+; \d+ open tracked issue\(s\), \d+ fixed by a "
                         r"published release|(closed|would close) SEC-\d+ \(v[\d.]+\)|"
                         r"error: SEC-\d+: (no done transition|GET x: HTTP 502)")
    assert [line for line in lines if not allowed.fullmatch(line)] == []


def test_a_stalled_git_fails_its_lookups_without_naming_the_finding(git, capsys):
    def stalling(argv):
        if argv[:2] == ["log", "-i"]:
            raise subprocess.TimeoutExpired(["git", *argv], rsj.GIT_TIMEOUT)
        return git(argv)

    # The commit-message index times out: advisory lookups fail, a Dependabot alert still closes.
    assert _run(stalling, FakeJira()) == (["SEC-1"], 7)
    err = capsys.readouterr().err
    assert "error: SEC-5: git log -i timed out" in err.splitlines()
    assert REPORTED.lower() not in err.lower() and "CVE-" not in err


@pytest.mark.platforms("linux", "macos")
def test_local_git_cuts_off_a_git_child_that_never_answers(tmp_path, monkeypatch):
    fake = tmp_path / "git"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(rsj, "GIT_TIMEOUT", 0.5)
    with pytest.raises(subprocess.TimeoutExpired):
        rsj.local_git(["log"])


@pytest.fixture
def replies(monkeypatch):
    """Queue urlopen outcomes (exceptions)."""
    queue: list = []

    def urlopen(req, timeout):
        raise queue.pop(0)

    monkeypatch.setattr(rsj.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(rsj.time, "sleep", lambda s: None)
    return queue


def _http_error(url: str, code: int, body: dict) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "x", {}, io.BytesIO(json.dumps(body).encode()))


def test_errors_name_neither_the_advisory_nor_the_alert(replies):
    for url in (f"{GH}/security-advisories/{REPORTED}", f"{GH}/dependabot/alerts/4242"):
        replies.extend([_http_error(url, 502, {})] * rsj.ATTEMPTS)
        with pytest.raises(rsj.RequestFailed) as err:
            rsj.http_fetch("Bearer x")("GET", url, None)
        assert REPORTED not in str(err.value) and "4242" not in str(err.value)


def test_jira_rejections_report_field_names_not_messages(replies):
    url = f"{JIRA}/rest/api/3/issue/SEC-1/transitions"
    replies.append(_http_error(url, 400, {"errorMessages": ["secretpkg"],
                                          "errors": {"resolution": "secretpkg"}}))
    with pytest.raises(rsj.RequestFailed) as err:
        rsj.http_fetch("Basic x")("POST", url, {})
    assert "resolution" in str(err.value) and "secretpkg" not in str(err.value)


@cache
def _close_if() -> str:
    yaml = pytest.importorskip("hermes_yaml")
    workflow = yaml.safe_load((REPO / ".github/workflows/release-security-jira.yml").read_text())
    return workflow["jobs"]["close"]["if"]


def _completed(name: str, title: str, conclusion: str = "success",
               head: str = "NousResearch/hermes-agent") -> dict:
    return {"github": {"repository": "NousResearch/hermes-agent", "event_name": "workflow_run",
                       "ref": "refs/heads/main", "event": {"workflow_run": {
                           "name": name, "display_title": title, "conclusion": conclusion,
                           "head_repository": {"full_name": head}}}}}


@pytest.mark.parametrize(("run", "closes"), [
    (_completed("Stable Release", "Stable release rc.2-v0.24.0"), True),
    (_completed("Stable Release Publication", "Stable Release Publication"), True),
    (_completed("Stable Release Publication", "Stable Release Publication", "skipped"), False),
    (_completed("Stable Release", "Stable release rc.2-v0.24.0", conclusion="failure"), False),
    (_completed("Stable Release", "Canary release canary.20261130T065826Z-v0.23.5"), False),
    (_completed("Stable Release", "Commit release commit.abc"), False),
    (_completed("Stable Release", "Stable release rc.2-v0.24.0", head="fork/hermes-agent"), False),
])
def test_runs_after_stable_releases_only(run, closes):
    assert gha.condition(_close_if(), run) is closes
