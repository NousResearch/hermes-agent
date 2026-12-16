"""Context pages keep real matches visible through the model-facing storage boundary."""

import json

import pytest

from tools.builtin.files import tool as file_tool
from tools.results import maybe_persist_tool_result


@pytest.mark.parametrize("engine", ["default", "grep"])
def test_context_uses_the_engine_filename_boundary(tmp_path, monkeypatch, engine):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    path = tmp_path / "file-12-name.py"
    path.write_text("at src/app.py:123: missing\nsaffronneedle\n12:34:56\n")
    task = f"search-context-{engine}"
    if engine == "grep":
        searcher = file_tool._get_file_ops(task).searcher
        result = searcher._search_with_grep("saffronneedle", str(path), None, 1, 0, "content", 1)
        page = result.to_dict()
        later = searcher._search_with_grep("saffronneedle", str(path), None, 1, 1, "content", 1).to_dict()
    else:
        def search(offset):
            return json.loads(file_tool.search_tool("saffronneedle", path=str(path), limit=1,
                                                   context=1, offset=offset, task_id=task))
        page, later = search(0), search(1)
    assert page["total_count"] == 1, page
    assert [(m["line"], m.get("is_context", False)) for m in page["matches"]] == [(1, True), (2, False), (3, True)]
    assert all(m["path"].replace("\\", "/").endswith("/file-12-name.py") for m in page["matches"])
    assert not later.get("matches")


def test_large_context_page_keeps_every_hit_inline(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    path = tmp_path / "many.txt"
    labels = [f"saffronneedle{i:02d}" for i in range(50)]
    lines = ["ordinary".ljust(400, "x")] * 400
    for i, label in enumerate(labels):
        lines[3 + i * 8] = label
    path.write_text("\n".join(lines))
    for context in (0, 3):
        raw = file_tool.search_tool("saffronneedle", path=str(path), context=context, limit=50,
                                    task_id=f"search-budget-{context}")
        inline = maybe_persist_tool_result(raw, "search_files", "probe")
        page = json.loads(raw)
        assert page["total_count"] == len(labels), page.get("error")
        assert all(label in inline for label in labels)
        assert not page.get("truncated")
        assert page.get("context_rows_omitted", 0) == (300 if context else 0)
