"""Regression for #124582: the memory tool had no find-and-splice edit, so a
partial edit of one clause of a packed multi-fact entry could only be expressed
as a whole-entry ``replace`` — silently discarding the sibling facts in the same
entry. The ``patch`` action splices ``old_text`` → ``new_text`` inside the
matched entry, preserving the rest of the entry verbatim."""

import json

import pytest

from tools.memory_tool import memory_tool
from tools.memory_tool_store import MemoryStore
from hermes_cli.write_approval_commands import _changed_entries

PACKED = "todo: item A; item B; item C"


@pytest.fixture
def packed_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    s = MemoryStore(memory_char_limit=500, user_char_limit=300)
    s.add("memory", PACKED)
    return s


@pytest.mark.parametrize("sibling", ["Atlas", "AtlasX reviews Monday"])
def test_staged_patch_pins_the_literal_span(packed_store, sibling):
    from approval import write_approval
    from tools import skill_provenance
    from tools.memory_tool import apply_memory_pending

    original = "Atlas reviews Monday"
    packed_store.add("memory", original)
    packed_store.add("memory", sibling)
    token = skill_provenance.set_current_write_origin(skill_provenance.BACKGROUND_REVIEW)
    try:
        staged = json.loads(memory_tool(action="patch", old_text="Atlas ", content="Orion ", store=packed_store))
    finally:
        skill_provenance.reset_current_write_origin(token)
    assert staged.get("staged"), staged
    pending = write_approval.get_pending(write_approval.MEMORY, staged["pending_id"])
    assert pending["payload"]["matched_entry"] == original
    assert apply_memory_pending(pending["payload"], packed_store)["success"]
    assert packed_store._entries_for("memory") == [PACKED, "Orion reviews Monday", sibling]


@pytest.mark.parametrize("old_text, content, field", [
    (" ", "x", "old_text"), (42, "x", "old_text"), ("Call", " ", "content"),
    ("Call", "Call", "no-op"), ("00", "42", "appears 2 times"), ("Call", "x" * 64, "chars"),
])
def test_invalid_patch_is_not_queued_for_approval(tmp_path, monkeypatch, old_text, content, field):
    from approval import write_approval
    from tools import skill_provenance

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    store = MemoryStore(memory_char_limit=64)
    store.add("memory", "Call Atlas 1000")
    store.add("memory", "Atlas")
    token = skill_provenance.set_current_write_origin(skill_provenance.BACKGROUND_REVIEW)
    try:
        result = json.loads(memory_tool(action="patch", old_text=old_text, content=content, store=store))
    finally:
        skill_provenance.reset_current_write_origin(token)
    assert not write_approval.list_pending(write_approval.MEMORY)
    assert not result["success"] and field in result["error"]


@pytest.mark.parametrize("batch", [False, True])
def test_oversized_patch_preview_refuses_rewrite_without_backup(tmp_path, monkeypatch, batch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    store = MemoryStore(memory_char_limit=32)
    path = store._path_for("memory")
    path.parent.mkdir(parents=True, exist_ok=True)
    original = "x" * 40
    path.write_text(original, encoding="utf-8")
    for new in ("short", "y" * 40):
        if batch:
            result = store.resolve_batch_entries("memory", [
                {"action": "patch", "old_text": original, "content": new}])
        else:
            result = store.patch("memory", original, new, preview_only=True)
        assert not result["success"] and "limit" in result["error"]
        assert path.read_bytes() == original.encode() and not list(path.parent.glob("*.bak*"))


class TestPatchSingleOp:
    def test_single_patch_previous_entry_is_reported(self):
        assert _changed_entries({
            "patched_entry_before": PACKED,
            "patched_entry_after": "todo: item A; item B done; item C",
        }, "patched") == [PACKED]

    def test_patch_splices_only_the_matched_span(self, packed_store):
        result = json.loads(memory_tool(
            action="patch", old_text="item B", new_text="item B done", store=packed_store))
        assert result["success"] is True
        assert packed_store._entries_for("memory") == ["todo: item A; item B done; item C"]

    def test_patch_returns_before_and_after(self, packed_store):
        result = json.loads(memory_tool(
            action="patch", old_text="item B", new_text="item B done", store=packed_store))
        assert result["patched_entry_before"] == PACKED
        assert result["patched_entry_after"] == "todo: item A; item B done; item C"

    def test_patch_requires_old_text(self, packed_store):
        result = json.loads(memory_tool(action="patch", new_text="x", store=packed_store))
        assert result["success"] is False
        assert "old_text" in result["error"]

    def test_patch_requires_new_text(self, packed_store):
        result = json.loads(memory_tool(action="patch", old_text="item B", store=packed_store))
        assert result["success"] is False
        # Deleting the whole entry would drop the sibling facts; point at a longer span instead.
        assert "patch a longer span" in result["error"]

    def test_patch_unmatched_old_text_fails_without_write(self, packed_store):
        result = json.loads(memory_tool(
            action="patch", old_text="item Z", new_text="whatever", store=packed_store))
        assert result["success"] is False
        assert packed_store._entries_for("memory") == [PACKED]

    def test_patch_multi_entry_match_is_rejected(self, packed_store):
        packed_store.add("memory", "also mentions item B elsewhere")
        result = json.loads(memory_tool(
            action="patch", old_text="item B", new_text="x", store=packed_store))
        assert result["success"] is False
        assert packed_store._entries_for("memory") == [PACKED, "also mentions item B elsewhere"]


class TestPatchStoreLevel:
    def test_store_patch_method(self, packed_store):
        result = packed_store.patch("memory", "item B", "item B done")
        assert result["success"] is True
        assert packed_store._entries_for("memory") == ["todo: item A; item B done; item C"]

    def test_patch_rejects_a_span_repeated_within_the_entry(self, tmp_path, monkeypatch):
        # Replacing every occurrence rewrote sibling facts that shared the span.
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        s = MemoryStore(memory_char_limit=500)
        entry = "Jeff drinks tea in the morning; his wife drinks tea at night"
        s.add("memory", entry)
        single = s.patch("memory", "tea", "coffee")
        batch = s.apply_batch("memory", [{"action": "patch", "old_text": "tea", "content": "coffee"}])
        for result in (single, batch):
            assert result["success"] is False
            assert "appears 2 times" in result["error"]
        assert s._entries_for("memory") == [entry]
        assert s.patch("memory", "drinks tea in the morning", "drinks coffee in the morning")["success"] is True
        assert s._entries_for("memory") == ["Jeff drinks coffee in the morning; his wife drinks tea at night"]


def _store_with(tmp_path, monkeypatch, entry):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    s = MemoryStore(memory_char_limit=500)
    s.add("memory", entry)
    return s


def _patch(store, shape, old_text, content):
    if shape == "single":
        return store.patch("memory", old_text, content)
    return store.apply_batch("memory", [{"action": "patch", "old_text": old_text, "content": content}])


@pytest.mark.parametrize("shape", ["single", "batch"])
def test_patch_rejects_an_overlapping_repeat(tmp_path, monkeypatch, shape):
    # str.count misses overlaps: '00' is twice in '1000', and the edit saved 'Timeout 150 ms'.
    s = _store_with(tmp_path, monkeypatch, "Timeout 1000 ms")
    result = _patch(s, shape, "00", "5")
    assert result["success"] is False and "appears 2 times" in result["error"]
    assert s._entries_for("memory") == ["Timeout 1000 ms"]


@pytest.mark.parametrize("shape", ["single", "batch"])
@pytest.mark.parametrize("entry,old_text,content,expected", [
    ("Jeff drinks tea tonight", "tea ", "coffee ", "Jeff drinks coffee tonight"),
    ("Lives in NewYork", "New", "New ", "Lives in New York"),
])
def test_patch_spans_keep_their_whitespace(tmp_path, monkeypatch, shape, entry, old_text, content, expected):
    # The single call stripped old_text only (double space); the batch stripped both (a no-op).
    s = _store_with(tmp_path, monkeypatch, entry)
    assert _patch(s, shape, old_text, content)["success"] is True
    assert s._entries_for("memory") == [expected]


class TestPatchBatch:
    def test_batch_reports_the_entry_each_patch_produced(self, packed_store):
        result = packed_store.apply_batch("memory", [
            {"action": "patch", "old_text": "item B", "content": "item B done"},
            {"action": "patch", "old_text": "item C", "content": "item C done"},
        ])
        assert result["patched_entries"] == {1: PACKED, 2: "todo: item A; item B done; item C"}
        assert result["patched_entries_after"] == {
            1: "todo: item A; item B done; item C", 2: "todo: item A; item B done; item C done"}

    def test_patch_op_in_batch(self, packed_store):
        result = packed_store.apply_batch("memory", [
            {"action": "patch", "old_text": "item B", "new_text": "item B done"},
        ])
        assert result["success"] is True
        assert packed_store._entries_for("memory") == ["todo: item A; item B done; item C"]

    def test_patch_op_without_content_points_at_a_longer_span(self, packed_store):
        result = packed_store.apply_batch("memory", [{"action": "patch", "old_text": "item B", "content": ""}])
        assert result["success"] is False
        assert "patch a longer span" in result["error"]
        assert packed_store._entries_for("memory") == [PACKED]

    def test_patch_op_counts_as_destructive_for_staging(self, packed_store):
        # patch rewrites part of an entry: it must be staged (matched_entry pinned)
        # exactly like replace, never replayed against a newer entry.
        from tools.memory_tool import destructive_ops
        ops = destructive_ops({"action": "batch", "operations": [
            {"action": "patch", "old_text": "item B", "new_text": "x"}]})
        assert [op["action"] for op in ops] == ["patch"]
