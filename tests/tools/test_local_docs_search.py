"""local_docs_search reads only inside approved folders and reflects the folder as it is now."""

import json
import os

import pytest

from tools.local_docs_search_tool import approved_roots, local_docs_search


def _search(query, roots):
    return json.loads(local_docs_search(query, config={"local_docs": {"roots": roots}}))


def test_off_without_approved_folders():
    assert approved_roots({}) == []
    assert approved_roots({"local_docs": {"roots": "not-a-list"}}) == []
    assert "error" in json.loads(local_docs_search("anything", config={}))


@pytest.mark.platforms("posix")  # creates symlinks
def test_search_stays_inside_approved_folder(tmp_path):
    approved, outside = tmp_path / "notes", tmp_path / "elsewhere"
    approved.mkdir()
    outside.mkdir()
    (approved / "plan.md").write_text("intro\nThe quarterly zebra budget is due Friday.\n", encoding="utf-8")
    (approved / ".env").write_text("zebra budget SECRET=1\n", encoding="utf-8")
    (approved / "big.txt").write_text("zebra budget " + "x" * 1_100_000, encoding="utf-8")
    (outside / "secret.md").write_text("zebra budget outside the approved folder\n", encoding="utf-8")
    os.symlink(outside / "secret.md", approved / "escape.md")
    os.symlink(outside, approved / "linked_dir")

    out = _search("Zebra BUDGET", [str(approved)])
    assert [r["path"] for r in out["results"]] == [str(approved / "plan.md")]
    hit = out["results"][0]
    assert hit["line"] == 2 and "quarterly zebra budget" in hit["snippet"] and hit["modified"]

    # Moving the file out of scope removes it from the very next search (no index, no cache).
    (approved / "plan.md").rename(outside / "plan.md")
    assert _search("zebra budget", [str(approved)])["results"] == []
    # A root that is too broad is refused, not walked.
    assert _search("zebra", [os.path.expanduser("~")])["skipped_roots"]
