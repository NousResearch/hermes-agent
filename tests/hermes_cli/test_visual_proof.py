"""Visual comparison proof is bound to the revision Review shows.

``hermes visual-proof attach`` stamps a comparison report with HEAD and a fingerprint of the
uncommitted tree; ``/api/git/review/visual-proof`` returns it for Review, marking it stale once
the files or the commit move on.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server

SHIFTED_CONTROL = {
    "name": "checkout",
    "status": "FAIL",
    "changed_pct": 4.2,
    "regions": [{"bbox": [640, 312, 180, 48], "changed_pixels": 7200, "density": 0.83}],
    "reasons": ["4.2% changed, over the 0.2% threshold"],
    "capture": {"viewport": {"width": 1280, "height": 800}, "masks": [[0, 0, 1280, 64]]},
    "artifacts": {"diff": "checkout/last/diff.png"},
}
UNSTABLE_ANIMATION = {"name": "spinner", "status": "REVIEW", "error": "rendering never stabilised",
                      "regions": [], "capture": {"viewport": [1280, 800]}}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def _attach(repo: Path, report: dict, step: str) -> None:
    path = repo.parent / f"{step}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "visual-proof", "--cwd", str(repo), "attach", str(path),
         "--step", step],
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "app.css").write_text(".pay { margin: 0 }\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    (root / "app.css").write_text(".pay { margin: 0; display: flex }\n", encoding="utf-8")
    return root


@pytest.fixture
def client():
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous is None:
            if hasattr(web_server.app.state, "auth_required"):
                delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous


def _proof(client, repo: Path) -> dict:
    resp = client.get("/api/git/review/visual-proof", params={"path": str(repo)})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_attached_proof_reaches_review_with_regions_and_inconclusive_capture(client, repo):
    status_before = _git(repo, "status", "--porcelain")
    _attach(repo, SHIFTED_CONTROL, "pay button")
    _attach(repo, UNSTABLE_ANIMATION, "loading spinner")

    data = _proof(client, repo)
    by_step = {r["step"]: r for r in data["receipts"]}
    assert data["summary"] == {"match": 0, "changed": 1, "inconclusive": 1, "stale": 0, "total": 2}
    shifted = by_step["pay button"]
    assert shifted["outcome"] == "changed" and shifted["stale"] is None
    assert shifted["regions"] == [[640.0, 312.0, 180.0, 48.0]]
    assert shifted["masks"] == [{"rect": [0.0, 0.0, 1280.0, 64.0], "selector": None}]
    assert shifted["viewport"] == {"width": 1280, "height": 800}
    assert shifted["sha"] == _git(repo, "rev-parse", "HEAD").strip()
    spinner = by_step["loading spinner"]
    assert spinner["outcome"] == "inconclusive"
    assert spinner["reasons"][0] == "rendering never stabilised"
    # Attaching proof never shows up as a change in the tree it fingerprints.
    assert _git(repo, "status", "--porcelain") == status_before


def test_later_code_change_invalidates_the_proof(client, repo):
    _attach(repo, SHIFTED_CONTROL, "pay button")
    assert _proof(client, repo)["receipts"][0]["stale"] is None

    (repo / "app.css").write_text(".pay { margin: 4px; display: flex }\n", encoding="utf-8")
    edited = _proof(client, repo)
    assert edited["receipts"][0]["stale"] == "worktree"
    assert edited["summary"]["changed"] == 0 and edited["summary"]["stale"] == 1

    _git(repo, "commit", "-qam", "nudge")
    assert _proof(client, repo)["receipts"][0]["stale"] == "commit"
