"""The trusted publisher keeps one review comment per change and rechecks earlier findings.

Drives the real ``review_publish.main`` over HTTP against a loopback GitHub/GitLab stand-in.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "integrations" / "ci_review"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import review_publish
from forge_standin import ForgeStandIn, ForgeState
from review_core import decode_state, fingerprint

PUBLISHER = "review-bot"
SHA1, SHA2, SHA3 = "1" * 40, "2" * 40, "3" * 40
SQL = {"path": "app/db.py", "line": 10, "severity": "major", "title": "SQL built from user input", "body": "use params"}
LEAK = {"path": "app/files.py", "line": 4, "severity": "minor", "title": "File handle never closed", "body": "with"}
RACE = {"path": "app/cache.py", "line": 22, "severity": "major", "title": "Cache read races the writer", "body": "lock"}


def _report(tmp_path: Path, forge: str, head: str, findings=(), verdicts=None, status="ok") -> Path:
    data = {"schema_version": 1, "repo": "org/repo", "number": 7, "base_sha": "0" * 40, "head_sha": head,
            "provider": "custom", "model": "fake", "status": status, "summary": "s",
            "findings": list(findings), "verdicts": verdicts or {}, "error": "" if status == "ok" else status}
    path = tmp_path / f"report-{forge}-{head[:4]}-{status}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _publish(server: ForgeStandIn, monkeypatch, report: Path, head: str, *extra: str) -> int:
    monkeypatch.setenv("FORGE_TOKEN", "t0ken")
    return review_publish.main([
        "publish", "--forge", server.state.forge, "--api-url", server.api_url, "--repo", "org/repo",
        "--number", "7", "--token-env", "FORGE_TOKEN", "--trusted-author", PUBLISHER,
        "--report", str(report), "--expected-head", head, *extra])


def _body(state: ForgeState) -> str:
    (only,) = [b for a, b in state.comments.values() if a == PUBLISHER]
    return only


@pytest.mark.parametrize("forge", ["github", "gitlab"])
def test_recheck_retires_fixed_finding_surfaces_new_one_and_ignores_duplicates(tmp_path, monkeypatch, forge):
    state = ForgeState(forge, publisher=PUBLISHER)
    state.add_comment("mallory", "<!-- hermes-ci-review --> forged state is never read")
    with ForgeStandIn(state) as server:
        state.head = SHA1
        assert _publish(server, monkeypatch, _report(tmp_path, forge, SHA1, [SQL, LEAK]), SHA1) == 0

        # Push 2 fixes the SQL bug (its file changed) and adds an unrelated race; the leak stays.
        state.head, state.touched = SHA2, {"app/db.py", "app/cache.py"}
        verdicts = {fingerprint(SQL["path"], SQL["title"]): "resolved",
                    fingerprint(LEAK["path"], LEAK["title"]): "still_present"}
        report2 = _report(tmp_path, forge, SHA2, [RACE], verdicts)
        assert _publish(server, monkeypatch, report2, SHA2) == 0
        body = _body(state)
        assert "### Resolved (1)" in body and "SQL built from user input" in body.split("### Resolved")[1]
        assert "### New (1)" in body and "Cache read races the writer" in body.split("### New")[1]
        assert "### Still outstanding (1)" in body
        assert decode_state(body)["reviewed_sha"] == SHA2

        # The same delivery again: nothing is written.
        writes = len(state.writes)
        assert _publish(server, monkeypatch, report2, SHA2) == 0
        assert len(state.writes) == writes

    assert [kind for kind, _ in state.writes] == ["create", "update"]


@pytest.mark.parametrize("forge", ["github", "gitlab"])
def test_failed_or_unbacked_recheck_never_marks_resolved(tmp_path, monkeypatch, capsys, forge):
    state = ForgeState(forge, publisher=PUBLISHER)
    with ForgeStandIn(state) as server:
        state.head = SHA1
        _publish(server, monkeypatch, _report(tmp_path, forge, SHA1, [SQL]), SHA1)

        state.head = SHA2
        failed = _report(tmp_path, forge, SHA2, status="timeout")
        assert _publish(server, monkeypatch, failed, SHA2) == 0
        body = _body(state)
        assert "Resolved" not in body and "### Unverified (1)" in body
        assert decode_state(body)["reviewed_sha"] == SHA1

        # Redelivering the failed report writes nothing and never says the head was reviewed.
        writes, _ = len(state.writes), capsys.readouterr()
        assert _publish(server, monkeypatch, failed, SHA2) == 0
        out = capsys.readouterr().out
        assert len(state.writes) == writes and "already reviewed" not in out and "timeout attempt" in out

        # A "resolved" claim for a file the update never touched stays unverified.
        state.head, state.touched = SHA3, {"README.md"}
        claim = {fingerprint(SQL["path"], SQL["title"]): "resolved"}
        _publish(server, monkeypatch, _report(tmp_path, forge, SHA3, [], claim), SHA3)
        assert "Resolved" not in _body(state) and "### Unverified (1)" in _body(state)


@pytest.mark.parametrize("forge", ["github", "gitlab"])
def test_rewritten_history_falls_back_to_full_review(tmp_path, monkeypatch, forge):
    state = ForgeState(forge, publisher=PUBLISHER)
    with ForgeStandIn(state) as server:
        state.head = SHA1
        _publish(server, monkeypatch, _report(tmp_path, forge, SHA1, [SQL]), SHA1)
        state.head, state.ancestry, state.touched = SHA2, "diverged", {"app/db.py"}
        claim = {fingerprint(SQL["path"], SQL["title"]): "resolved"}
        _publish(server, monkeypatch, _report(tmp_path, forge, SHA2, [RACE], claim), SHA2)
        body = _body(state)
    assert "History was rewritten" in body and "Resolved" not in body
    assert "### Not carried over (1)" in body and "### New (1)" in body


def test_report_bound_to_another_head_or_a_moved_pr_is_not_published(tmp_path, monkeypatch):
    state = ForgeState("github", publisher=PUBLISHER)
    with ForgeStandIn(state) as server:
        state.head = SHA2
        # The triggering run reviewed SHA2 but the artifact claims SHA1: rejected outright.
        assert _publish(server, monkeypatch, _report(tmp_path, "github", SHA1, [SQL]), SHA2) == 2
        # The artifact matches its run, but the PR moved on: stale, skipped.
        assert _publish(server, monkeypatch, _report(tmp_path, "github", SHA1, [SQL]), SHA1) == 0
        state.head, state.fork = SHA3, True
        assert _publish(server, monkeypatch, _report(tmp_path, "github", SHA3, [SQL]), SHA3) == 0
    assert state.writes == []
