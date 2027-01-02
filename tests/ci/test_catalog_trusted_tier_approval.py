"""scripts/ci/catalog_trusted_tier_approval.py: which catalog changes need a named approval, and whose counts."""

from __future__ import annotations

import base64
import http.client
import io
import sys
import urllib.error
import urllib.parse
from email.message import Message
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import catalog_trusted_tier_approval as gate
from hermes_cli import plugin_catalog

ENTRY = 'name: {name}\nrepo: https://github.com/o/{name}\nsha: "{sha}"\n'
TEKNIUM, MARK, OTHER = {"id": 127238744}, {"id": 274530371}, {"id": 1}


def _pr(number: int, files: list[dict], reviews: list[dict], changed_files: int | None = None,
        into: str = "main", fork: bool | str = False, indexed: bool = True,
        base_repo: str = "o/r") -> dict:
    """An open PR on head ``h``; a fork PR (``fork`` = its owner, or True) is invisible to the
    commit lookup, as on GitHub. ``base_repo`` other than ``o/r`` is a PR filed in another repo
    (e.g. a fork's own PR whose head is our branch): the commit lookup returns it, but
    ``/repos/o/r/pulls/<n>`` does not know it."""
    return {"number": number, "state": "open",
            "base": {"sha": "b", "ref": into, "repo": {"full_name": base_repo}},
            "head": {"sha": "h", "ref": "topic", "repo": {"owner": {"login": (fork if isinstance(fork, str) else "fork") if fork else "o"}}},
            "changed_files": len(files) if changed_files is None else changed_files,
            "_files": files, "_reviews": reviews, "_fork": fork,
            "_indexed": indexed}


def _github(base: dict[str, str], head: dict[str, str], prs: list[dict], search_status: int = 200):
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
        page_one = urllib.parse.parse_qs(query).get("page", ["1"]) == ["1"]
        if route == "/repos/o/r/commits/h/pulls":
            return 200, [pr for pr in prs if not pr["_fork"]] if page_one else []
        if route == "/search/issues":  # a just-opened PR may not be indexed yet
            if search_status != 200:
                return search_status, None
            return 200, {"items": [{"number": pr["number"]} for pr in prs if pr["_indexed"]]}
        if route == "/repos/o/r/pulls":
            head_ref = urllib.parse.parse_qs(query)["head"][0]
            same_branch = [pr for pr in prs
                           if f"{pr['head']['repo']['owner']['login']}:{pr['head']['ref']}" == head_ref]
            return 200, same_branch if page_one else []
        if route.startswith("/repos/o/r/compare/"):
            return 200, {"merge_base_commit": {"sha": "mb"}}
        parts = route.split("/")  # ['', 'repos', 'o', 'r', 'pulls', N, (files|reviews)]
        pr = by_number.get(int(parts[5]))
        if pr is None or pr["base"]["repo"]["full_name"] != "o/r":
            return 404, None
        if len(parts) == 6:
            return 200, pr
        return 200, pr[f"_{parts[6]}"] if page_one else []

    return fetch, posted


def _status(monkeypatch, fetch, posted, relayed: int = 7) -> str:
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.delenv("RUN_URL", raising=False)
    argv = ["--sha", "h", "--base", "main", "--relay-title", f"Relay PR {relayed}"]
    assert gate.main(argv, fetch=fetch) == 0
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
    # Too many entries to read within the shared API budget: gated without reading them.
    bulk = [{"filename": f"plugin-catalog/e{n}.yaml", "status": "modified"}
            for n in range(gate.MAX_ENTRIES_READ + 1)]
    fetch, posted = _github(base, head, [_pr(7, bulk, [])])
    assert _status(monkeypatch, fetch, posted) == "failure"


def test_the_head_needs_a_named_standing_approval_on_a_pr_into_main(monkeypatch):
    def review(user, state, commit="h"):
        return {"user": user, "state": state, "commit_id": commit}

    assert gate.approved_by([review(OTHER, "APPROVED"), review(None, "APPROVED")], "h") == []
    # A later comment leaves the approval standing; a later dismissal or change request voids it.
    assert gate.approved_by([review(TEKNIUM, "APPROVED"), review(TEKNIUM, "COMMENTED")], "h") == ["teknium1"]
    assert gate.approved_by([review(TEKNIUM, "APPROVED"), review(TEKNIUM, "DISMISSED"),
                             review(MARK, "APPROVED"), review(MARK, "CHANGES_REQUESTED")], "h") == []
    # An approval of an earlier head does not carry to a force-pushed one.
    assert gate.approved_by([review(TEKNIUM, "APPROVED", commit="old")], "h") == []
    assert gate.approved_by([review(MARK, "CHANGES_REQUESTED"), review(MARK, "APPROVED")], "h") == [
        "unsupportedpastels"]

    # Two PRs from one fork branch share head h: one into main, one into a side branch that
    # already holds the entry. The commit lookup sees neither (forks), so they are found through
    # the relayed number and that branch. The side-branch PR never speaks for the status, so only
    # a named approval on the PR into main turns it green, whichever PR the relay ran for.
    base = {"plugin-catalog/x.yaml": ENTRY.format(name="x", sha="a" * 40)}
    head = {"plugin-catalog/x.yaml": base["plugin-catalog/x.yaml"] + "tier: verified\n"}
    promotion = [{"filename": "plugin-catalog/x.yaml", "status": "modified"}]
    side = _pr(8, [], [], into="side", fork=True, indexed=False)
    # A stacked PR alone (into a side branch, nothing into main at its head) gets no status at
    # all: a pending nobody settles would hang its checks forever.
    for stacked in (side, _pr(8, [], [], into="side")):
        fetch, posted = _github(base, head, [stacked])
        monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
        assert gate.main(["--sha", "h", "--base", "main", "--relay-title", "Relay PR 8"], fetch=fetch) == 0
        assert posted == []
    for reviewer, expected in ((OTHER, "failure"), (MARK, "success")):
        gated = _pr(7, promotion, [review(reviewer, "APPROVED")], fork=True, indexed=False)
        fetch, posted = _github(base, head, [side, gated])
        assert _status(monkeypatch, fetch, posted, relayed=8) == expected
        fetch, posted = _github(base, head, [side, gated])
        assert _status(monkeypatch, fetch, posted, relayed=7) == expected

    # Anyone can open a duplicate PR into main at a public head commit. The approval belongs to
    # the commit, so an unapproved duplicate cannot hold the approved head red.
    approved = _pr(7, promotion, [review(MARK, "APPROVED")], fork=True)
    duplicate = _pr(9, promotion, [], fork="mallory")  # another fork: found only through search
    fetch, posted = _github(base, head, [approved, duplicate])
    assert _status(monkeypatch, fetch, posted, relayed=9) == "success"
    # A flood of duplicates, older or newer, neither hides the approval nor multiplies the
    # diff reads: the grants are read once for the head.
    late = _pr(500, promotion, [review(MARK, "APPROVED")], fork=True)
    flood = [late] + [_pr(100 + n, promotion, [], fork=f"m{n}") for n in range(25)]
    fetch, posted = _github(base, head, flood)
    reads = []
    assert _status(monkeypatch, lambda m, path, b: (reads.append(path), fetch(m, path, b))[1],
                   posted, relayed=110) == "success"
    assert sum("/files" in path for path in reads) == 1
    # Search down (its rate limit is low): the relayed PR is still judged, and a run that loses
    # the PR it would need fails closed rather than keeping the head's old status.
    monkeypatch.setattr(gate, "SEARCH_BACKOFF_S", 0)
    fetch, posted = _github(base, head, [approved, duplicate], search_status=403)
    assert _status(monkeypatch, fetch, posted, relayed=7) == "success"
    fetch, posted = _github(base, head, [approved, duplicate], search_status=403)
    assert _status(monkeypatch, fetch, posted, relayed=9) == "failure"
    # A PR filed in ANOTHER repo whose head is this commit (a fork's own PR from our branch) comes
    # back from the commit lookup; it is not judged, and the run still gives its verdict.
    elsewhere = _pr(132, promotion, [], base_repo="someone/fork-of-r", indexed=False)
    fetch, posted = _github(base, head, [approved, elsewhere])
    assert _status(monkeypatch, fetch, posted, relayed=7) == "success"

def test_reviewed_scan_findings_need_a_named_approval_when_added_changed_or_carried_to_a_new_pin():
    """The list lets a scanner finding through at a pin: adding it, editing it or bumping the pin under
    it is a maintainer's review of that commit, never an author's own call."""
    review = [{"pattern_id": "env_exfil_curl", "file": "SKILL.md", "lines": [4], "reason": "vendor key to vendor API"}]
    old = {"name": "p", "sha": "a" * 40}
    assert gate._grant(old, {**old, "reviewed_scan_findings": review}) == "reviewed_scan_findings applied at this pin"
    reviewed = {**old, "reviewed_scan_findings": review}
    assert gate._grant(reviewed, {**reviewed, "sha": "b" * 40}) == "reviewed_scan_findings applied at this pin"
    assert gate._grant(reviewed, {**reviewed, "reviewed_scan_findings": review * 2}) is not None
    # Unchanged list at the same pin, or the list dropped: grants nothing.
    assert gate._grant(reviewed, {**reviewed, "description": "x"}) is None
    assert gate._grant(reviewed, {**old, "sha": "b" * 40}) is None


@pytest.mark.parametrize(("change", "gated"), [
    ({"subdir": "plugins/other"}, True),
    ({"repo": "https://github.com/someone-else/p"}, True),
    ({"some_future_key": "x"}, True),
    ({"description": "reworded", "screenshots": ["https://github.com/o/p/raw/a/s.png"]}, False),
])
def test_a_reviewed_entry_needs_approval_for_any_change_beyond_display_keys(change, gated):
    """The exemption covers one plugin's content: re-pointing the entry at another directory or repo at
    the same sha (or any key not known to be display-only) reuses it for content no maintainer read."""
    reviewed = {"name": "p", "repo": "https://github.com/o/p", "sha": "a" * 40, "subdir": "plugins/p",
                "reviewed_scan_findings": [{"pattern_id": "env_exfil_curl", "file": "SKILL.md", "lines": [4], "reason": "r"}]}
    assert (gate._grant(reviewed, {**reviewed, **change}) is not None) is gated


_AUTO = {"sha": "a" * 40, "reason": "Security bump"}
_AUTO_ENTRY = {"name": "p", "repo": "https://github.com/o/p", "sha": "a" * 40, "subdir": "plugins/p"}


@pytest.mark.parametrize("value", [_AUTO, True, False, 0, "", "yes", [], {}])
def test_setting_reviewed_auto_apply_to_anything_needs_a_named_approval(value):
    """Malformed and falsy values too: what counts as harmless is not the PR author's call."""
    assert gate._grant(_AUTO_ENTRY, {**_AUTO_ENTRY, "reviewed_auto_apply": value}) is not None
    assert gate._grant(None, {**_AUTO_ENTRY, "reviewed_auto_apply": value}) is not None


@pytest.mark.parametrize(("change", "gated"), [
    ({"sha": "b" * 40}, True),
    ({"repo": "https://github.com/someone-else/p"}, True),
    ({"subdir": "plugins/other"}, True),
    ({"tier": "verified"}, True),
    ({"reviewed_auto_apply": {**_AUTO, "reason": "reworded"}}, True),
    ({"some_future_key": "x"}, True),
    ({"description": "reworded", "known_issues": ["x"]}, False),
    ({"reviewed_auto_apply": None}, False),
    ({"reviewed_auto_apply": None, "sha": "b" * 40}, False),
])
def test_an_entry_carrying_reviewed_auto_apply_needs_approval_beyond_display_keys(change, gated):
    """The review covers one pin of one plugin; withdrawing it, alone or with an ordinary bump, grants nothing."""
    reviewed = {**_AUTO_ENTRY, "reviewed_auto_apply": _AUTO}
    assert (gate._grant(reviewed, {**reviewed, **change}) is not None) is gated
    without = {key: value for key, value in reviewed.items() if key != "reviewed_auto_apply"}
    assert gate._grant(reviewed, {**without, "sha": "b" * 40}) is None


def test_only_an_approver_greens_a_pr_that_sets_reviewed_auto_apply(monkeypatch):
    path = "plugin-catalog/p.yaml"
    plain = ENTRY.format(name="p", sha="b" * 40)
    head = plain + f'reviewed_auto_apply:\n  sha: "{"b" * 40}"\n  reason: Security bump\n'
    for reviewer, expected in ((OTHER, "failure"), (MARK, "success")):
        review = {"user": reviewer, "state": "APPROVED", "commit_id": "h"}
        fetch, posted = _github({path: ENTRY.format(name="p", sha="a" * 40)}, {path: head},
                                [_pr(7, [{"filename": path, "status": "modified"}], [review])])
        assert _status(monkeypatch, fetch, posted) == expected
    fetch, posted = _github({path: head}, {path: plain}, [_pr(7, [{"filename": path, "status": "modified"}], [])])
    assert _status(monkeypatch, fetch, posted) == "success"
    assert len(posted[-1]["description"]) < 140  # posted whole, not cut at GitHub's limit


@pytest.mark.parametrize(("was", "now", "gated"), [
    (None, '">=0.24.0"', True),  # a default from that Hermes on; an unknown version passes it
    (None, "yes", True),  # Hermes reads YAML 1.1, where these are true
    (None, "on", True),
    ('">=99.0.0"', '">=0.1.0"', True),
    ("true", '">=0.24.0"', True),
    ('">=0.24.0"', '">=0.24.0"', False),
    ("yes", "true", False),
    (None, "false", False),
    ('">=0.24.0"', None, False),
])
def test_every_form_of_default_needs_a_named_approval_when_set_or_changed(monkeypatch, was, now, gated):
    """The change also bumps the pin, so an entry that keeps its default still takes updates freely."""
    def entry(sha, default):
        return ENTRY.format(name="p", sha=sha * 40) + "tier: official\n" + (f"default: {default}\n" if default else "")

    path = "plugin-catalog/p.yaml"
    fetch, posted = _github({path: entry("a", was)}, {path: entry("b", now)},
                            [_pr(7, [{"filename": path, "status": "modified"}], [])])
    assert _status(monkeypatch, fetch, posted) == ("failure" if gated else "success")


@pytest.mark.parametrize(("tier", "change", "gated"), [
    ("official", {"repo": "https://github.com/someone-else/p"}, True),
    ("verified", {"subdir": "plugins/other"}, True),
    ("verified", {"subdir": None}, True),
    ("official", {"sha": "b" * 40, "version": "1.1.0"}, False),
    ("community", {"repo": "https://github.com/someone-else/p"}, False),
    ("official", {"name": "q"}, True),
    ("official", {"tier": "community", "repo": "https://github.com/someone-else/p"}, True),
    ("verified", {"tier": "community", "subdir": "plugins/other"}, True),
    ("verified", {"tier": None, "repo": "https://github.com/someone-else/p"}, True),
])
def test_a_trusted_entry_needs_approval_to_point_at_another_repo_or_directory(tier, change, gated):
    old = {"name": "p", "repo": "https://github.com/o/p", "sha": "a" * 40, "subdir": "plugins/p", "tier": tier}
    assert (gate._grant(old, {**old, **change}) is not None) is gated
    # No subdir and an empty one are both the repository root.
    root = {key: value for key, value in old.items() if key != "subdir"}
    assert gate._grant(root, {**root, "subdir": ""}) is None


P, Q = "plugin-catalog/p.yaml", "plugin-catalog/q.yaml"
GONE = "entry deleted or renamed away"


def _tiered(tier: str | None, name: str = "p", sha: str = "a") -> str:
    return ENTRY.format(name=name, sha=sha * 40) + (f"tier: {tier}\n" if tier else "")


@pytest.mark.parametrize("tier", ["official", "verified"])
@pytest.mark.parametrize(("path", "head", "gated"), [
    (None, None, [f"{P}: {{tier}} {GONE}"]),  # deleted
    (P, _tiered("community"), [f"{P}: {{tier}} -> community"]),
    (P, _tiered(None, sha="b"), [f"{P}: {{tier}} -> community"]),  # no tier reads as community
    (P, _tiered(None) + "tier:\n", [f"{P}: {{tier}} -> community"]),
    # A rename counts as the entry gone and a new one, also when the content (and its ``name``) is the same.
    (Q, "same", [f"{Q}: new entry -> {{tier}}", f"{P}: {{tier}} {GONE}"]),
    (Q, _tiered("community", "q"), [f"{P}: {{tier}} {GONE}"]),
    # Out of the catalog: another directory or extension.
    ("docs/p.yaml", "same", [f"{P}: {{tier}} {GONE}"]),
    ("plugin-catalog/old/p.yaml", "same", [f"{P}: {{tier}} {GONE}"]),
    ("plugin-catalog/p.txt", "same", [f"{P}: {{tier}} {GONE}"]),
])
def test_giving_up_a_trusted_entry_needs_a_named_approval(monkeypatch, tier, path, head, gated):
    """Installs follow an entry by name, and each of these frees the name or the trust it carried."""
    base = {P: _tiered(tier)}
    change = ({"filename": P, "status": "removed"} if path is None else {"filename": P, "status": "modified"}
              if path == P else {"filename": path, "previous_filename": P, "status": "renamed"})
    tree = {} if path is None else {path: base[P] if head == "same" else head}
    pr = _pr(7, [change], [])
    fetch, posted = _github(base, tree, [pr])
    assert gate.gated_entries(fetch, "o/r", pr) == [line.format(tier=tier) for line in gated]
    assert _status(monkeypatch, fetch, posted) == "failure"
    fetch, posted = _github(base, tree, [_pr(7, [change], [{"user": MARK, "state": "APPROVED", "commit_id": "h"}])])
    assert _status(monkeypatch, fetch, posted) == "success"


@pytest.mark.parametrize(("was", "now"), [("official", "verified"), ("verified", "official")])
def test_a_move_between_the_trusted_tiers_needs_a_named_approval(monkeypatch, was, now):
    """Each tier says something of its own: ``verified`` vouches for the company behind the plugin."""
    pr = _pr(7, [{"filename": P, "status": "modified"}], [])
    fetch, posted = _github({P: _tiered(was)}, {P: _tiered(now)}, [pr])
    assert gate.gated_entries(fetch, "o/r", pr) == [f"{P}: {was} -> {now}"]
    assert _status(monkeypatch, fetch, posted) == "failure"


@pytest.mark.parametrize("tier", ["community", None])
@pytest.mark.parametrize(("change", "head"), [
    ({"filename": P, "status": "removed"}, {}),
    ({"filename": Q, "previous_filename": P, "status": "renamed"}, {Q: "same"}),
    ({"filename": Q, "previous_filename": P, "status": "renamed"}, {Q: _tiered("community", "q", "b")}),
    ({"filename": "docs/p.yaml", "previous_filename": P, "status": "renamed"}, {"docs/p.yaml": "same"}),
    ({"filename": P, "status": "modified"}, {P: _tiered("community", sha="b") + "description: reworded\n"}),
])
def test_a_community_entry_may_be_deleted_renamed_and_edited_freely(monkeypatch, tier, change, head):
    base = {P: _tiered(tier)}
    head = {path: base[P] if text == "same" else text for path, text in head.items()}
    fetch, posted = _github(base, head, [_pr(7, [change], [])])
    assert _status(monkeypatch, fetch, posted) == "success"


def test_one_trusted_entry_among_deleted_ones_holds_the_pr(monkeypatch):
    """The shape of the weekly ``catalog-dead-repos.yml`` PR."""
    base = {P: _tiered("verified"), Q: _tiered("community", "q"), "plugin-catalog/r.yaml": _tiered(None, "r")}
    pr = _pr(7, [{"filename": path, "status": "removed"} for path in base], [])
    fetch, posted = _github(base, {}, [pr])
    assert gate.gated_entries(fetch, "o/r", pr) == [f"{P}: verified {GONE}"]
    assert _status(monkeypatch, fetch, posted) == "failure"


@pytest.mark.parametrize("default", [True, ">=0.24.0"])
@pytest.mark.parametrize(("change", "gated"), [
    ({"platforms": []}, True),
    ({"platforms": None}, True),
    ({"requires_hermes": ">=0.1.0"}, True),
    ({"requires_hermes": ""}, True),
    ({"requires_hermes": ">=0.30.0"}, True),  # fewer homes: asks too, the direction is not judged
    ({"category": "general"}, True),
    ({"category": None}, True),  # read as ``desktop``
    ({"sha": "b" * 40, "version": "1.1.0", "description": "reworded"}, False),
    ({"default": False, "platforms": []}, False),
])
def test_a_default_entry_needs_approval_to_change_which_homes_install_it(default, change, gated):
    old = {"name": "p", "repo": "https://github.com/o/p", "sha": "a" * 40, "tier": "official", "default": default,
           "platforms": ["linux"], "requires_hermes": ">=0.23.0", "category": "platform"}
    assert (gate._grant(old, {**old, **change}) is not None) is gated
    # An entry that is no default installs nowhere by itself.
    plain = {**old, "default": False}
    assert gate._grant(plain, {**plain, **change, "default": False}) is None


def test_a_default_entry_may_spell_out_what_hermes_reads_when_a_key_is_missing():
    old = {"name": "p", "repo": "https://github.com/o/p", "sha": "a" * 40, "tier": "official", "default": True}
    spelled = {**old, "platforms": [], "requires_hermes": "", "category": "desktop"}
    assert gate._grant(old, spelled) is None and gate._grant(spelled, old) is None


@pytest.mark.parametrize(("status", "head"), [("modified", {P: ENTRY.format(name="p", sha="a" * 40)}), ("removed", {})])
def test_an_entry_unreadable_before_the_change_needs_a_named_approval(monkeypatch, status, head):
    """What it was (a trusted tier, another source) is unknown."""
    fetch, posted = _github({P: "tier: [official\n"}, head, [_pr(7, [{"filename": P, "status": status}], [])])
    assert _status(monkeypatch, fetch, posted) == "failure"


@pytest.mark.parametrize("path", ["plugin-catalog/p.YAML", "plugin-catalog/p.Yml", "Plugin-Catalog/p.yaml"])
def test_an_entry_in_another_letter_case_is_still_an_entry(monkeypatch, path):
    """Windows matches ``*.yaml`` without case, so Hermes there loads the file."""
    fetch, posted = _github({}, {path: ENTRY.format(name="p", sha="a" * 40) + "tier: official\n"},
                            [_pr(7, [{"filename": path, "status": "added"}], [])])
    assert _status(monkeypatch, fetch, posted) == "failure"


REMOVED = "plugin-catalog/removed.yaml"
TWO_ROWS = "removed:\n- name: bad\n  repo: https://github.com/o/bad\n  reason: r\n- name: worse\n"


@pytest.mark.parametrize(("head", "gated"), [
    ("removed:\n- name: worse\n", ["name bad", "repo github.com/o/bad"]),
    ("removed:\n- name: bad\n- name: worse\n", ["repo github.com/o/bad"]),
    ("removed: []\n", ["name bad", "name worse", "repo github.com/o/bad"]),
    (None, ["name bad", "name worse", "repo github.com/o/bad"]),  # renamed away
    ("removed: [\n", ["name bad", "name worse", "repo github.com/o/bad"]),  # Hermes reads a broken list as empty
    (TWO_ROWS + "- name: third\n", []),
    (TWO_ROWS.replace("reason: r", "reason: reworded"), []),
    # A name is matched as it is written, so a URL there no longer refuses its other spellings.
    ("removed:\n- name: bad\n- name: https://github.com/o/bad\n- name: worse\n", ["repo github.com/o/bad"]),
    (TWO_ROWS.replace("name: bad", "name: Bad"), ["name bad"]),
    (TWO_ROWS.replace("https://github.com/o/bad", "git@github.com:O/Bad.git"), []),  # the same repo
])
def test_taking_a_plugin_off_the_removal_list_needs_a_named_approval(monkeypatch, head, gated):
    """The list is what stops an install of a pulled plugin; adding to it stays open to everyone."""
    change = ({"filename": REMOVED, "status": "modified"} if head is not None else
              {"filename": "plugin-catalog/old.txt", "previous_filename": REMOVED, "status": "renamed"})
    pr = _pr(7, [change], [])
    fetch, posted = _github({REMOVED: TWO_ROWS}, {} if head is None else {REMOVED: head}, [pr])
    assert gate.gated_entries(fetch, "o/r", pr) == [f"{REMOVED}: no longer blocks {item}" for item in gated]
    assert _status(monkeypatch, fetch, posted) == ("failure" if gated else "success")


def test_a_repo_url_is_read_as_hermes_reads_it():
    """The gate carries its own copy of the rule, since it runs without the rest of the checkout."""
    urls = [f"{pad}{start}{host}{sep}{path}{end}{pad}"
            for start, sep in (("https://", "/"), ("http://", ":8443/"), ("ssh://git@", "/"), ("git@", ":"), ("", ":"),
                               ("", "/"), ("https://[", "/"))
            for host in ("github.com", "WWW.GitHub.com", "www.gitlab.com")
            for path in ("o/bad", "O/Bad", "/o/bad", "o/bad.git/x")
            for end in ("", ".git", "/", ".git/", "/.git", ".GIT", "//", "?tab=readme", "#sub")
            for pad in ("", " ")]
    urls += ["", "/", "bad", "https://", "file:///srv/bad.git"]
    assert {url: gate._normalize_repo(url) for url in urls} == {url: plugin_catalog._normalize_repo(url) for url in urls}


@pytest.mark.parametrize(("base", "expected"), [
    (None, "success"),  # no list yet
    (TWO_ROWS, "success"),
    ("removed: [\n", "failure"),
])
def test_a_removal_list_unreadable_before_the_change_needs_a_named_approval(monkeypatch, base, expected):
    """Nothing says which rows the change dropped."""
    fetch, posted = _github({} if base is None else {REMOVED: base}, {REMOVED: TWO_ROWS},
                            [_pr(7, [{"filename": REMOVED, "status": "modified"}], [])])
    assert _status(monkeypatch, fetch, posted) == expected


@pytest.mark.parametrize(("change", "expected"), [
    ({"filename": "Plugin-Catalog/removed.yaml", "status": "added"}, "failure"),
    ({"filename": "plugin-catalog/Removed.YAML", "status": "added"}, "failure"),
    ({"filename": "Plugin-Catalog/removed.yaml", "status": "removed"}, "failure"),
    ({"filename": "docs/old.yaml", "previous_filename": "plugin-catalog/REMOVED.yaml", "status": "renamed"}, "failure"),
    ({"filename": "Plugin-Catalog/p.yaml", "status": "added"}, "failure"),
    ({"filename": "plugin-catalog/README.md", "status": "modified"}, "success"),  # not an entry
    ({"filename": "plugin-catalog/q.yaml", "status": "added"}, "success"),
])
def test_a_catalog_path_in_another_letter_case_needs_a_named_approval(monkeypatch, change, expected):
    """A checkout that ignores letter case has one file for both spellings."""
    kept = {REMOVED: TWO_ROWS, "plugin-catalog/p.yaml": ENTRY.format(name="p", sha="a" * 40) + "tier: official\n"}
    text = "removed: []\n" if "removed" in change["filename"].lower() else ENTRY.format(name="p", sha="b" * 40)
    fetch, posted = _github(kept, {**kept, change["filename"]: text}, [_pr(7, [change], [])])
    assert _status(monkeypatch, fetch, posted) == expected


def test_an_agents_source_and_removal_list_follow_the_plugin_rules(monkeypatch):
    removed, agent = "agent-catalog/removed.yaml", "agent-catalog/desk.yaml"
    entry = ENTRY.format(name="desk", sha="a" * 40)
    row = "- name: worse\n  repo: https://github.com/o/worse\n"
    repo_only = "- repo: https://github.com/o/bad\n"
    base = {removed: "removed:\n" + row + repo_only, agent: entry + "tier: verified\n"}
    cases = [
        (removed, "removed:\n" + row, True),  # Hermes refuses an agent by its repo alone
        (removed, "removed:\n- name: worse\n" + repo_only, True),
        (removed, "removed:\n- name: worse\n- name: x\n  repo: git@github.com:O/worse.git\n" + repo_only, False),
        (removed, base[removed] + "- name: third\n", False),
        (removed, "removed: [\n", True),
        (agent, entry + "tier: verified\nsubdir: agents/other\n", True),
        (agent, entry + "tier: community\nsubdir: agents/other\n", True),
        (agent, entry + "tier: community\n", True),
        (agent, base[agent].replace("a" * 40, "b" * 40), False),
    ]
    for path, head, gated in cases:
        fetch, posted = _github(base, {**base, path: head}, [_pr(7, [{"filename": path, "status": "modified"}], [])])
        assert _status(monkeypatch, fetch, posted) == ("failure" if gated else "success"), (path, head)
    # Unreadable on either side, even when the other side blocks nothing.
    for before, after in (("removed: [\n", base[removed]), ("removed: []\n", "removed: [\n")):
        fetch, posted = _github({removed: before}, {removed: after},
                                [_pr(7, [{"filename": removed, "status": "modified"}], [])])
        assert _status(monkeypatch, fetch, posted) == "failure", (before, after)


@pytest.mark.parametrize("path", ["agent-catalog/p.YAML", "Agent-Catalog/p.yaml", "agent-catalog/Removed.yaml",
                                  "Agent-Catalog/removed.yaml", "agent-catalog/.YAML"])
def test_an_agent_catalog_path_in_another_letter_case_needs_a_named_approval(monkeypatch, path):
    fetch, posted = _github({}, {path: "removed: []\n"}, [_pr(7, [{"filename": path, "status": "added"}], [])])
    assert _status(monkeypatch, fetch, posted) == "failure"


@pytest.mark.parametrize("path", ["agent-catalog/BUNDLED/desk/SOUL.md", "Agent-Catalog/bundled/desk/SOUL.md"])
def test_an_official_agents_package_is_matched_without_letter_case(monkeypatch, path):
    pr = _pr(7, [{"filename": path, "status": "added"}], [])
    fetch, posted = _github({}, {}, [pr])
    assert gate.gated_entries(fetch, "o/r", pr) == ["agent-catalog/bundled/desk: bundled agent package changed"]
    assert _status(monkeypatch, fetch, posted) == "failure"


@pytest.mark.parametrize("method,error", [
    ("GET", http.client.RemoteDisconnected("Remote end closed connection without response")),
    ("POST", urllib.error.HTTPError("url", 502, "Bad Gateway", Message(), None)),
    ("GET", urllib.error.HTTPError("url", 503, "Service Unavailable", Message(), None)),
])
def test_verdict_replays_only_the_failed_request(monkeypatch, method, error):
    class Response(io.BytesIO):
        status = 201 if method == "POST" else 200

    response = Response(b'{}')
    opened = Mock(side_effect=[error, response])
    monkeypatch.setattr(gate.urllib.request, "urlopen", opened)
    monkeypatch.setattr(gate.time, "sleep", lambda _: None)
    assert gate.github_fetch("test")(method, "/repos/o/r/statuses/sha", {}) == (response.status, {})
    assert opened.call_count == 2
    assert opened.call_args_list[0] == opened.call_args_list[1]


def test_verdict_does_not_retry_a_permissions_error(monkeypatch):
    opened = Mock(side_effect=urllib.error.HTTPError("url", 403, "Forbidden", Message(), None))
    monkeypatch.setattr(gate.urllib.request, "urlopen", opened)
    with pytest.raises(urllib.error.HTTPError, match="403"):
        gate.github_fetch("test")("GET", "/repos/o/r", None)
    opened.assert_called_once()


def test_a_failed_first_lookup_still_blocks_the_head_before_dying(monkeypatch):
    # A withdrawn approval relays a run; if its first read fails, the older green must not stand.
    posted: list[dict] = []

    def fetch(method, path, body):
        if method == "POST":
            posted.append(body)
            return 201, {}
        raise urllib.error.HTTPError("url", 403, "Forbidden", Message(), None)

    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    with pytest.raises(urllib.error.HTTPError):
        gate.main(["--sha", "h", "--base", "main", "--relay-title", "Relay PR 7"], fetch=fetch)
    assert [p["state"] for p in posted] == ["pending"]


def test_a_used_up_rate_limit_is_waited_out_only_when_it_ends_inside_the_job(monkeypatch, capsys):
    clock = [1000.0]
    monkeypatch.setattr(gate.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(gate.time, "time", lambda: clock[0])
    monkeypatch.setattr(gate.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    class Created(io.BytesIO):
        status = 201

    def refused_until(reset: int):
        def urlopen(request, timeout):
            if clock[0] >= reset:
                return Created(b"{}")
            headers = Message()
            headers["X-RateLimit-Remaining"], headers["X-RateLimit-Reset"] = "0", str(reset)
            body = io.BytesIO(b'{"message": "API rate limit exceeded for installation."}')
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", headers, body)
        return urlopen

    monkeypatch.setattr(gate.urllib.request, "urlopen", refused_until(1120))
    assert gate.github_fetch("test")("POST", "/repos/o/r/statuses/sha", {}) == (201, {})

    started = clock[0]
    monkeypatch.setattr(gate.urllib.request, "urlopen", refused_until(int(started) + 1800))
    with pytest.raises(urllib.error.HTTPError, match="403"):
        gate.github_fetch("test")("POST", "/repos/o/r/statuses/sha", {})
    assert clock[0] == started  # no idle runner for a wait the job cannot outlast
    assert "API rate limit exceeded for installation" in capsys.readouterr().out


def test_only_open_heads_without_a_verdict_since_their_failed_run_are_judged_again():
    failed_at, before, after = "2026-12-31T01:00:00Z", "2026-12-31T00:50:00Z", "2026-12-31T01:10:00Z"
    sha = {number: str(number) * 40 for number in range(1, 8)}

    def pr(number, status, state="OPEN", base="main", head=None):
        context = {"context": {"state": status[0], "createdAt": status[1]}} if status else None
        return {"state": state, "baseRefName": base, "headRefOid": head or sha[number],
                "commits": {"nodes": [{"commit": {"status": context}}]}}

    prs = [pr(1, None), pr(2, ("PENDING", after)),
           pr(3, ("SUCCESS", before)),  # the review that woke the failed run was never judged
           pr(4, ("SUCCESS", after)), pr(5, None, state="MERGED"), pr(6, None, base="side"), pr(7, None, head="f" * 40)]

    def fetch(method, path, body):
        if path == "/graphql":
            return 200, {"data": {"repository": {f"p{i}": found for i, found in enumerate(prs)}}}
        assert "status=failure" in path
        return 200, {"workflow_runs": [{"display_title": f"{sha[n]} Relay PR {n}", "created_at": failed_at} for n in sha]
                     + [{"display_title": "Missed heads", "created_at": failed_at}]}

    assert gate.missed_heads(fetch, "o/r", "main", before) == [
        {"sha": sha[n], "title": f"Relay PR {n}"} for n in (1, 2, 3)]


AGENT = 'name: {name}\nrepo: https://github.com/o/{name}\nsha: "{sha}"\ntier: {tier}\n'
DESK = "agent-catalog/desk.yaml"
SOUL = "agent-catalog/bundled/desk/SOUL.md"


@pytest.mark.parametrize(("base", "head", "files", "gated"), [
    ({}, {"agent-catalog/a.yaml": AGENT.format(name="a", sha="a" * 40, tier="community")}, None, []),
    ({}, {"agent-catalog/a.yaml": AGENT.format(name="a", sha="a" * 40, tier="verified")}, None,
     ["agent-catalog/a.yaml: new entry -> verified"]),
    ({}, {"agent-catalog/a.yaml": AGENT.format(name="a", sha="a" * 40, tier="official")}, None,
     ["agent-catalog/a.yaml: new entry -> official"]),
    ({"agent-catalog/a.yaml": AGENT.format(name="a", sha="a" * 40, tier="community")},
     {"agent-catalog/a.yaml": AGENT.format(name="a", sha="a" * 40, tier="verified")}, None,
     ["agent-catalog/a.yaml: community -> verified"]),
    # As for plugins, a new pin of an agent already at its tier needs an ordinary review only.
    ({"agent-catalog/a.yaml": AGENT.format(name="a", sha="a" * 40, tier="verified")},
     {"agent-catalog/a.yaml": AGENT.format(name="a", sha="b" * 40, tier="verified")}, None, []),
    ({}, {"agent-catalog/a.yaml": "tier: [official\n"}, None, ["agent-catalog/a.yaml: <unreadable> entry"]),
    ({"agent-catalog/removed.yaml": "removed: []\n"}, {"agent-catalog/removed.yaml": "removed: [{name: a}]\n"},
     None, []),
    # Official content that is not an entry file.
    ({}, {}, [{"filename": SOUL, "status": "modified"}],
     ["agent-catalog/bundled/desk: bundled agent package changed"]),
    ({}, {}, [{"filename": SOUL, "status": "removed"}],
     ["agent-catalog/bundled/desk: bundled agent package changed"]),
    ({}, {}, [{"filename": "docs/SOUL.md", "previous_filename": SOUL, "status": "renamed"}],
     ["agent-catalog/bundled/desk: bundled agent package changed"]),
    # An official listing pointed at somebody's repository keeps its tier, not its content.
    ({DESK: "name: desk\ntier: official\nbundled: true\n"},
     {DESK: AGENT.format(name="desk", sha="a" * 40, tier="official")}, None,
     [f"{DESK}: official agent no longer uses its bundled package"]),
], ids=["community", "verified", "official", "promotion", "pin-bump", "unreadable", "removed-list",
        "bundle-edit", "bundle-delete", "bundle-rename", "bundle-to-repo"])
def test_agent_entries_and_bundled_packages_follow_the_same_gate(monkeypatch, base, head, files, gated):
    def review(user, commit="h"):
        return {"user": user, "state": "APPROVED", "commit_id": commit}

    files = files or [{"filename": name, "status": "modified"} for name in head]
    pr = _pr(7, files, [])
    fetch, posted = _github(base, head, [pr])
    assert gate.gated_entries(fetch, "o/r", pr) == gated
    blocked = "failure" if gated else "success"
    # No review, a review by somebody else, and an approval of an earlier head all leave it blocked.
    for reviews, expected in (([], blocked), ([review(OTHER)], blocked), ([review(MARK, "old")], blocked),
                              ([review(MARK)], "success"), ([review(TEKNIUM)], "success")):
        fetch, posted = _github(base, head, [_pr(7, files, reviews)])
        assert _status(monkeypatch, fetch, posted) == expected
        assert posted[-1]["context"] == "Plugin catalog trusted-tier approval"  # the ruleset's name for it


A, B = "agent-catalog/a.yaml", "agent-catalog/b.yaml"


@pytest.mark.parametrize("tier", ["official", "verified"])
@pytest.mark.parametrize(("path", "content", "gated"), [
    (None, None, [f"{A}: {{tier}} {GONE}"]),  # deleted
    (A, AGENT.format(name="a", sha="a" * 40, tier="community"), [f"{A}: {{tier}} -> community"]),
    (A, AGENT.format(name="a", sha="b" * 40, tier=""), [f"{A}: {{tier}} -> community"]),
    (B, "same", [f"{B}: new entry -> {{tier}}", f"{A}: {{tier}} {GONE}"]),
    (B, AGENT.format(name="b", sha="a" * 40, tier="community"), [f"{A}: {{tier}} {GONE}"]),
    ("docs/a.yaml", "same", [f"{A}: {{tier}} {GONE}"]),
    ("plugin-catalog/a.yaml", "same", ["plugin-catalog/a.yaml: new entry -> {tier}", f"{A}: {{tier}} {GONE}"]),
], ids=["deleted", "demoted", "tier-emptied", "renamed", "renamed-and-demoted", "moved-out", "moved-to-plugins"])
def test_giving_up_a_trusted_agent_needs_a_named_approval(monkeypatch, tier, path, content, gated):
    """A copy follows its agent by name, so a trusted name is not given up on an ordinary review."""
    old = AGENT.format(name="a", sha="a" * 40, tier=tier)
    head = {path: old if content == "same" else content} if path else {}
    change = ({"filename": A, "status": "modified" if path else "removed"} if path in (None, A) else
              {"filename": path, "previous_filename": A, "status": "renamed"})
    pr = _pr(7, [change], [])
    fetch, posted = _github({A: old}, head, [pr])
    assert gate.gated_entries(fetch, "o/r", pr) == [line.format(tier=tier) for line in gated]
    assert _status(monkeypatch, fetch, posted) == "failure"


@pytest.mark.parametrize("change", [{"filename": A, "status": "removed"},
                                    {"filename": B, "previous_filename": A, "status": "renamed"}])
def test_a_community_agent_is_deleted_or_renamed_on_an_ordinary_review(monkeypatch, change):
    old = AGENT.format(name="a", sha="a" * 40, tier="community")
    fetch, posted = _github({A: old}, {B: old} if change["filename"] == B else {}, [_pr(7, [change], [])])
    assert _status(monkeypatch, fetch, posted) == "success"


BUNDLED = "name: {name}\ntier: official\nbundled: true\n"
PACKAGE = "agent-catalog/bundled/{}: bundled agent package changed"


@pytest.mark.parametrize(("head", "files", "gated"), [
    ({}, [{"filename": DESK, "status": "removed"}], [f"{DESK}: official {GONE}"]),
    ({}, [{"filename": DESK, "status": "removed"}, {"filename": SOUL, "status": "removed"}],
     [PACKAGE.format("desk"), f"{DESK}: official {GONE}"]),
    # The folder goes and the listing stays, so the listing would name a package that is not there.
    ({DESK: BUNDLED.format(name="desk")}, [{"filename": SOUL, "status": "removed"}], [PACKAGE.format("desk")]),
    ({B: BUNDLED.format(name="b")},
     [{"filename": B, "previous_filename": DESK, "status": "renamed"},
      {"filename": "agent-catalog/bundled/b/SOUL.md", "previous_filename": SOUL, "status": "renamed"}],
     [PACKAGE.format("b"), PACKAGE.format("desk"), f"{B}: new entry -> official", f"{DESK}: official {GONE}"]),
    ({DESK: AGENT.format(name="desk", sha="a" * 40, tier="community")}, [{"filename": DESK, "status": "modified"}],
     [f"{DESK}: official -> community"]),
], ids=["listing", "listing-and-folder", "folder", "both-renamed", "handed-to-a-repo"])
def test_giving_up_a_bundled_agent_needs_a_named_approval(monkeypatch, head, files, gated):
    def reviewed(*reviews):
        return _github({DESK: BUNDLED.format(name="desk")}, head, [_pr(7, files, list(reviews))])

    assert gate.gated_entries(reviewed()[0], "o/r", _pr(7, files, [])) == gated
    assert _status(monkeypatch, *reviewed()) == "failure"
    assert _status(monkeypatch, *reviewed({"user": MARK, "state": "APPROVED", "commit_id": "h"})) == "success"


HOSTED = "name: desk\ntier: community\nbundled: true\n"
OUTSIDE = AGENT.format(name="desk", sha="a" * 40, tier="community")


@pytest.mark.parametrize(("base", "head", "files", "gated"), [
    ({}, {DESK: HOSTED}, [{"filename": DESK, "status": "added"}, {"filename": SOUL, "status": "added"}],
     [PACKAGE.format("desk"), f"{DESK}: community agent now uses a bundled package"]),
    ({DESK: HOSTED}, {DESK: HOSTED}, [{"filename": SOUL, "status": "modified"}], [PACKAGE.format("desk")]),
    ({DESK: OUTSIDE}, {DESK: HOSTED}, [{"filename": DESK, "status": "modified"}],
     [f"{DESK}: community agent now uses a bundled package"]),
    ({DESK: HOSTED}, {DESK: OUTSIDE}, [{"filename": DESK, "status": "modified"}],
     [f"{DESK}: community agent no longer uses its bundled package"]),
    ({DESK: HOSTED}, {}, [{"filename": DESK, "status": "removed"}], [f"{DESK}: bundled {GONE}"]),
], ids=["added", "package-edited", "from-a-repo", "to-a-repo", "listing-deleted"])
def test_a_community_package_that_nous_hosts_needs_a_named_approval(monkeypatch, base, head, files, gated):
    def reviewed(*reviews):
        return _github(base, head, [_pr(7, files, list(reviews))])

    assert gate.gated_entries(reviewed()[0], "o/r", _pr(7, files, [])) == gated
    assert _status(monkeypatch, *reviewed()) == "failure"
    assert _status(monkeypatch, *reviewed({"user": MARK, "state": "APPROVED", "commit_id": "h"})) == "success"
