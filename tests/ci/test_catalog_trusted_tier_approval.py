"""scripts/ci/catalog_trusted_tier_approval.py: which catalog changes need a named approval, and whose counts."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import catalog_trusted_tier_approval as gate

ENTRY = 'name: {name}\nrepo: https://github.com/o/{name}\nsha: "{sha}"\n'
TEKNIUM, MARK, OTHER = {"id": 127238744}, {"id": 274530371}, {"id": 1}


def _pr(number: int, files: list[dict], reviews: list[dict], changed_files: int | None = None) -> dict:
    return {"number": number, "state": "open", "base": {"sha": "b"}, "head": {"sha": "h"},
            "changed_files": len(files) if changed_files is None else changed_files,
            "_files": files, "_reviews": reviews}


def _github(base: dict[str, str], head: dict[str, str], prs: list[dict]):
    """A canned GitHub API: file trees at the merge base and the head, open PRs on head ``h``."""
    posted: list[dict] = []
    trees = {"mb": base, "h": head}
    by_number = {pr["number"]: pr for pr in prs}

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
        if route in ("/repos/o/r/commits/h/pulls", "/repos/o/r/pulls"):
            return 200, prs if page_one else []
        if route.startswith("/repos/o/r/compare/"):
            return 200, {"merge_base_commit": {"sha": "mb"}}
        parts = route.split("/")  # ['', 'repos', 'o', 'r', 'pulls', N, (files|reviews)]
        pr = by_number[int(parts[5])]
        if len(parts) == 6:
            return 200, pr
        return 200, pr[f"_{parts[6]}"] if page_one else []

    return fetch, posted


def _status(monkeypatch, fetch, posted) -> str:
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.delenv("RUN_URL", raising=False)
    assert gate.main(["--head", "o:b", "--sha", "h"], fetch=fetch) == 0
    # Pending goes up before judging, so a run that dies leaves the head blocked.
    assert posted[0]["state"] == "pending" and posted[-1]["context"] == gate.CONTEXT
    return posted[-1]["state"]


def test_only_trust_grants_are_gated(monkeypatch):
    base = {
        "plugin-catalog/kept.yaml": ENTRY.format(name="kept", sha="a" * 40) + "tier: verified\n",
        "plugin-catalog/promoted.yaml": ENTRY.format(name="promoted", sha="a" * 40),
        "plugin-catalog/defaulted.yaml": ENTRY.format(name="defaulted", sha="a" * 40) + "tier: verified\n",
        "plugin-catalog/plain.yaml": ENTRY.format(name="plain", sha="a" * 40),
    }
    head = {
        "plugin-catalog/kept.yaml": ENTRY.format(name="kept", sha="b" * 40) + "tier: verified\n",  # pin bump only
        "plugin-catalog/promoted.yaml": ENTRY.format(name="promoted", sha="a" * 40) + 'tier: "verified"\n',
        "plugin-catalog/defaulted.yaml": base["plugin-catalog/defaulted.yaml"] + "default: true\n",
        "plugin-catalog/moved.yaml": ENTRY.format(name="renamed", sha="a" * 40) + "tier: official\n",
        "plugin-catalog/plain.yaml": ENTRY.format(name="plain", sha="b" * 40) + "tier: community\n",
        "plugin-catalog/broken.yaml": "tier: [verified\n",
        "docs/verified.yaml": "tier: verified\n",
    }
    pr = _pr(7, [{"filename": name, "status": "modified"} for name in head], [])
    fetch, posted = _github(base, head, [pr])

    assert _status(monkeypatch, fetch, posted) == "failure"
    assert gate.gated_entries(fetch, "o/r", pr) == [
        "plugin-catalog/promoted.yaml: community -> verified",
        "plugin-catalog/defaulted.yaml: default: true newly set",
        "plugin-catalog/moved.yaml: new entry -> official",
        "plugin-catalog/broken.yaml: <unreadable> entry",
    ]

    ungated = [{"filename": name, "status": "modified"}
               for name in ("plugin-catalog/kept.yaml", "plugin-catalog/plain.yaml")]
    fetch, posted = _github(base, head, [_pr(7, ungated, [])])
    assert _status(monkeypatch, fetch, posted) == "success"
    # GitHub truncated the file list: what it dropped could be a promotion.
    fetch, posted = _github(base, head, [_pr(7, ungated, [], changed_files=3001)])
    assert _status(monkeypatch, fetch, posted) == "failure"


def test_status_needs_every_pr_on_the_head_and_a_named_standing_approval(monkeypatch):
    def review(user, state):
        return {"user": user, "state": state}

    assert gate.approved_by([review(OTHER, "APPROVED"), review(None, "APPROVED")]) == []
    # A later comment leaves the approval standing; a later dismissal or change request voids it.
    assert gate.approved_by([review(TEKNIUM, "APPROVED"), review(TEKNIUM, "COMMENTED")]) == ["teknium1"]
    assert gate.approved_by([review(TEKNIUM, "APPROVED"), review(TEKNIUM, "DISMISSED"),
                             review(MARK, "APPROVED"), review(MARK, "CHANGES_REQUESTED")]) == []
    assert gate.approved_by([review(MARK, "CHANGES_REQUESTED"), review(MARK, "APPROVED")]) == [
        "unsupportedpastels"]

    # Two open PRs share head h: the ungated one must not turn the shared status green for the
    # gated one; a named approval on the gated one does.
    base = {"plugin-catalog/x.yaml": ENTRY.format(name="x", sha="a" * 40)}
    head = {"plugin-catalog/x.yaml": base["plugin-catalog/x.yaml"] + "tier: verified\n"}
    promotion = [{"filename": "plugin-catalog/x.yaml", "status": "modified"}]
    ungated = _pr(8, [], [])
    fetch, posted = _github(base, head, [ungated, _pr(7, promotion, [review(OTHER, "APPROVED")])])
    assert _status(monkeypatch, fetch, posted) == "failure"
    fetch, posted = _github(base, head, [ungated, _pr(7, promotion, [review(MARK, "APPROVED")])])
    assert _status(monkeypatch, fetch, posted) == "success"
