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


@pytest.mark.parametrize("batch", [False, True])
def test_approximate_patch_explains_literal_retry(packed_store, batch):
    original = "Use tea\n  time today"
    assert packed_store.add("memory", original)["success"]

    def patch(old, new):
        if not batch:
            return packed_store.patch("memory", old, new)
        return packed_store.apply_batch("memory", [{"action": "patch", "old_text": old, "content": new}])

    path = packed_store._path_for("memory")
    before = path.read_bytes()
    miss = patch("tea time", "coffee")
    assert not miss["success"] and "exact" in miss["error"] and "old_text" in miss["error"]
    assert "no-op" in patch("today", "today")["error"]
    assert path.read_bytes() == before
    assert patch("tea\n  time", "coffee")["success"]
    packed_store.load_from_disk()
    assert packed_store.memory_entries == [PACKED, "Use coffee today"]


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


@pytest.mark.parametrize("prefix", ["§\n", "## ", "§\n## "])
@pytest.mark.parametrize("batched", [False, True], ids=["single", "batch"])
def test_display_prefix_pasted_from_memory_matches_only_whole_entry(
    tmp_path, monkeypatch, prefix, batched,
):
    """#154784: decoration in the prompt must not become part of old_text."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    store = MemoryStore()  # production memory budget, not a reduced test-only limit
    entry = "Termux gateway relay fix: keep the bridge alive while changing displays."
    sibling = "Evolve stack (VPS): NeMo Guardrails :8010 is a separate entry."
    assert store.add("memory", entry)["success"]
    assert store.add("memory", sibling)["success"]

    if batched:
        result = store.apply_batch("memory", [
            {"action": "patch", "old_text": prefix + entry, "content": "Bridge fixed."},
        ])
    else:
        result = store.patch("memory", prefix + entry, "Bridge fixed.")
    assert result["success"], result
    assert store._entries_for("memory") == ["Bridge fixed.", sibling]

    # An entry boundary inside old_text must NEVER consolidate two entries.
    joined = "§\nBridge fixed.\n§\n" + sibling
    refused = store.patch("memory", joined, "must not land")
    assert refused["success"] is False
    assert store._entries_for("memory") == ["Bridge fixed.", sibling]
