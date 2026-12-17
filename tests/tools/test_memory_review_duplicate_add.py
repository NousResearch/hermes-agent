"""A background review's ``add X`` + ``patch X`` never edits an identical X another session wrote.

The review's start snapshot lacks X, so its patch binds to "the entry my add creates". When
another session writes the same text first, the add is an idempotent no-op on disk and the
pinned patch would rewrite that session's entry. Two ``MemoryStore`` instances share one temp
memory dir; the second writes X before the review's write applies, stages, or is approved.
"""

from __future__ import annotations

import json

import pytest

from tools.memory_tool import MemoryStore, apply_memory_pending, capture_review_view, memory_tool
from tools.skill_provenance import (
    reset_current_write_origin, reset_review_attended, set_current_write_origin, set_review_attended)

ORIGINAL, UNRELATED = "Deploy target is staging-east", "Prefers short status updates"
MANUAL = "Deploy target is prod-west (manual)"
BATCH = [{"action": "add", "content": MANUAL},
         {"action": "patch", "old_text": "prod-west (manual)", "content": "staging-east (review)"}]


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path / "memories")
    review, other = MemoryStore(), MemoryStore()
    review.load_from_disk()
    other.load_from_disk()
    assert review.apply_batch("memory", [{"action": "add", "content": ORIGINAL},
                                         {"action": "add", "content": UNRELATED}])["success"]
    return review, other, tmp_path / "memories" / "MEMORY.md"


def _review_call(store, view, *, explicit, **args):
    origin, attended = set_current_write_origin("background_review"), set_review_attended(explicit)
    try:
        return json.loads(memory_tool(target="memory", store=store, review_view=view, **args))
    finally:
        reset_review_attended(attended)
        reset_current_write_origin(origin)


@pytest.mark.parametrize("path", ["direct-batch", "direct-split", "staged", "corrected-after-staging"])
def test_review_dependent_op_needs_its_add_to_create_the_entry(stores, path):
    review, other, memory_md = stores
    view = capture_review_view(review)
    explicit = path.startswith("direct")
    if path != "corrected-after-staging":
        assert other.patch("memory", "staging-east", "prod-west (manual)")["success"]
    if path == "direct-split":
        assert _review_call(review, view, explicit=True, operations=BATCH[:1])["success"]
        result = _review_call(review, view, explicit=True, operations=BATCH[1:])
    else:
        result = _review_call(review, view, explicit=explicit, operations=BATCH)
    if path == "corrected-after-staging":
        assert result.get("staged") is True
        assert other.patch("memory", "staging-east", "prod-west (manual)")["success"]
    from approval.write_approval import MEMORY, list_pending
    for record in list_pending(MEMORY):
        assert apply_memory_pending(record["payload"], other)["success"] is False

    assert MemoryStore._read_file(memory_md) == [MANUAL, UNRELATED]
    if path != "corrected-after-staging":
        assert result["success"] is False and not result.get("staged")


def test_foreground_duplicate_add_then_patch_still_edits_the_existing_entry(stores):
    review, _other, memory_md = stores
    assert review.patch("memory", "staging-east", "prod-west (manual)")["success"]
    result = json.loads(memory_tool(target="memory", store=review, operations=BATCH))
    assert result["success"] is True
    assert MemoryStore._read_file(memory_md) == ["Deploy target is staging-east (review)", UNRELATED]


@pytest.mark.parametrize("written_first", [False, True], ids=["review-created-it", "other-session-wrote-it"])
def test_review_keeps_its_own_entry_after_a_repeated_add(stores, written_first):
    """``add X, add X`` creates X once and skips the repeat: X is still the review's own, so a
    later edit of it applies. When another session wrote X first, both adds are skipped and the
    edit is refused, leaving that session's entry untouched."""
    review, other, memory_md = stores
    view = capture_review_view(review)
    if written_first:
        assert other.add("memory", MANUAL)["success"]
    twice = [{"action": "add", "content": MANUAL}, {"action": "add", "content": MANUAL}]
    assert _review_call(review, view, explicit=True, operations=twice)["success"]

    result = _review_call(review, view, explicit=True,
                          operations=[{"action": "patch", "old_text": "(manual)", "content": "(review)"}])

    assert result["success"] is not written_first
    expected = MANUAL if written_first else "Deploy target is prod-west (review)"
    assert MemoryStore._read_file(memory_md) == [ORIGINAL, UNRELATED, expected]
