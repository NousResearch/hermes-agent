"""scripts/ci/catalog_trusted_tier_approval.py: which tier changes need a named approval, and whose counts."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import catalog_trusted_tier_approval as gate

ENTRY = 'name: {name}\nrepo: https://github.com/o/{name}\nsha: "{sha}"\n'
TEKNIUM, MARK, OTHER = {"id": 127238744}, {"id": 274530371}, {"id": 1}


def _github(base: dict[str, str], head: dict[str, str], files: list[dict], reviews: list[dict]):
    """A canned GitHub API: file trees at the merge base and the head, the PR's files and reviews."""
    posted: list[dict] = []
    trees = {"mb": base, "h": head}
    pr = {"number": 7, "base": {"sha": "b"}, "head": {"sha": "h"}}

    def fetch(method, path, body):
        if method == "POST":
            posted.append(body)
            return 201, {}
        route, _, query = path.partition("?")
        if "/contents/" in route:
            text = trees[query.split("ref=")[1]].get(route.split("/contents/")[1])
            if text is None:
                return 404, None
            return 200, {"encoding": "base64", "content": base64.b64encode(text.encode()).decode()}
        page_one = "page=1" in query
        answers = {"/repos/o/r/pulls/7": pr, "/repos/o/r/compare/b...h": {"merge_base_commit": {"sha": "mb"}},
                   "/repos/o/r/pulls/7/files": files if page_one else [],
                   "/repos/o/r/pulls/7/reviews": reviews if page_one else []}
        return 200, answers[route]

    return fetch, posted


def _run(monkeypatch, fetch) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.delenv("RUN_URL", raising=False)
    assert gate.main(["--pr", "7"], fetch=fetch) == 0


def test_only_moves_onto_a_trusted_tier_are_gated(monkeypatch):
    base = {
        "plugin-catalog/kept.yaml": ENTRY.format(name="kept", sha="a" * 40) + "tier: verified\n",
        "plugin-catalog/promoted.yaml": ENTRY.format(name="promoted", sha="a" * 40),
        "plugin-catalog/plain.yaml": ENTRY.format(name="plain", sha="a" * 40),
    }
    head = {
        "plugin-catalog/kept.yaml": ENTRY.format(name="kept", sha="b" * 40) + "tier: verified\n",
        "plugin-catalog/promoted.yaml": ENTRY.format(name="promoted", sha="a" * 40) + 'tier: "verified"\n',
        "plugin-catalog/moved.yaml": ENTRY.format(name="renamed", sha="a" * 40) + "tier: official\n",
        "plugin-catalog/plain.yaml": ENTRY.format(name="plain", sha="b" * 40) + "tier: community\n",
        "plugin-catalog/broken.yaml": "tier: [verified\n",
        "docs/verified.yaml": "tier: verified\n",
    }
    files = [{"filename": name, "status": "modified"} for name in head]
    files[2]["status"] = "renamed"
    fetch, posted = _github(base, head, files, [])

    _run(monkeypatch, fetch)

    assert posted[0]["state"] == "failure" and posted[0]["context"] == gate.CONTEXT
    pr = {"number": 7, "base": {"sha": "b"}, "head": {"sha": "h"}}
    assert gate.gated_entries(fetch, "o/r", pr) == [
        "plugin-catalog/promoted.yaml: community -> verified",
        "plugin-catalog/moved.yaml: new entry -> official",
        "plugin-catalog/broken.yaml: new entry -> <unreadable>",
    ]

    community_only = {k: v for k, v in head.items() if k.endswith(("kept.yaml", "plain.yaml"))}
    fetch, posted = _github(base, community_only,
                            [{"filename": name, "status": "modified"} for name in community_only], [])
    _run(monkeypatch, fetch)
    assert posted[0]["state"] == "success"


def test_only_a_named_approvers_standing_approval_counts():
    def review(user, state):
        return {"user": user, "state": state}

    assert gate.approved_by([review(OTHER, "APPROVED"), review(None, "APPROVED")]) == []
    # A later comment leaves the approval standing; a later dismissal or change request voids it.
    assert gate.approved_by([review(TEKNIUM, "APPROVED"), review(TEKNIUM, "COMMENTED")]) == ["teknium1"]
    assert gate.approved_by([review(TEKNIUM, "APPROVED"), review(TEKNIUM, "DISMISSED"),
                             review(MARK, "APPROVED"), review(MARK, "CHANGES_REQUESTED")]) == []
    assert gate.approved_by([review(MARK, "CHANGES_REQUESTED"), review(MARK, "APPROVED")]) == [
        "unsupportedpastels"]
