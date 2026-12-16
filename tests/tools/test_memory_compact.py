"""Behaviour contract for compact memory prompt rendering."""

from tools.memory_tool_store import MemoryStore


def test_compact_render_keeps_only_the_first_line():
    store = MemoryStore(memory_char_limit=200)

    block = store._render_block("memory", ["line one\nline two", "single"], compact=True)

    assert "line one…" in block
    assert "line two" not in block
    assert "single" in block


def test_full_render_keeps_multiline_entries():
    store = MemoryStore(memory_char_limit=200)

    block = store._render_block("memory", ["line one\nline two"])

    assert "line one\nline two" in block
