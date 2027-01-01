"""Pages of one search add up although ripgrep lists files in another order on every run."""
import itertools
import json
import shutil

import pytest

from tools.builtin.files import search_pages
from tools.builtin.files.search import Searcher
from tools.builtin.files.tool import search_tool
from tools.builtin.files.tracking import _read_tracker, notify_other_tool_call

pytestmark = pytest.mark.skipif(not shutil.which("rg"), reason="needs ripgrep")
_chats = itertools.count()


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """23 files with one hit each, and a folder; every ripgrep run starts at another file."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    for i in range(23):
        (tmp_path / f"hit{i:02}.txt").write_text(f"before {i}\nneedle {i}\n", encoding="utf-8")
    (tmp_path / "hit_folder").mkdir()
    run, runs = Searcher._run_rg_bounded, itertools.count(1)

    def shuffled(self, words, fetch_limit, timeout, **kw):
        result = run(self, words, 10_000, timeout, **kw)
        text = result.stdout
        blocks = text.split("--\n") if "\n--\n" in text else text.splitlines(keepends=True)
        blocks.sort()
        turn = 7 * next(runs) % max(len(blocks), 1)
        mixed = ("--\n" if "\n--\n" in text else "").join(blocks[turn:] + blocks[:turn])
        result.stdout = "".join(mixed.splitlines(keepends=True)[:fetch_limit])
        return result

    monkeypatch.setattr(Searcher, "_run_rg_bounded", shuffled)
    return tmp_path


def _page(tree, offset, chat, limit=5, **search):
    return json.loads(search_tool(**{"pattern": "needle", "path": str(tree), **search}, offset=offset, limit=limit, task_id=chat))


def _rows(page):
    if "matches_text" in page:
        rows, path = [], ""
        for line in page["matches_text"].splitlines():
            if line.startswith("  "):
                rows.append((path, line))
            else:
                path = line
        return rows
    return [str(row) for row in page.get("matches") or page.get("files") or (page.get("counts") or {}).items()]


@pytest.mark.parametrize(("search", "total"), [
    ({}, 23), ({"context": 1}, 46), ({"output_mode": "files_only"}, 23), ({"output_mode": "count"}, 23),
    ({"target": "files", "pattern": "hit*"}, 24), ({"target": "files", "pattern": "hit*", "order": "modified"}, 24),
], ids=["text", "context", "files_only", "count", "names", "names_modified"])
def test_pages_show_every_row_once(tree, search, total):
    chat, seen, offset = f"pages{next(_chats)}", [], 0
    while True:
        page = _page(tree, offset, chat, **search)
        seen += _rows(page)
        offset += 5
        assert page.get("truncated", False) is (offset < total)
        if not page.get("truncated"):
            break
        assert f"offset={offset}" in page["_hint"]
    assert page["total_count"] == total
    assert len(seen) == len(set(seen)) == total


def test_a_page_asked_for_again_repeats_it_unless_files_may_have_changed(tree):
    chat = f"again{next(_chats)}"
    first, second = _page(tree, 0, chat), _page(tree, 5, chat)
    assert _page(tree, 5, chat) == second
    _page(tree, 0, f"other{next(_chats)}")  # another chat or subagent
    third = _page(tree, 10, chat)
    assert _page(tree, 5, chat) == second
    assert _rows(_page(tree, 5, chat, limit=10)) == _rows(second) + _rows(third)

    edited = {path for path, _line in _rows(second)}
    for path in edited:
        with open(path, "w", encoding="utf-8") as file:
            file.write("nothing here any more\n")
    notify_other_tool_call(chat)
    after = _page(tree, 5, chat)
    assert not edited & {path for path, _line in _rows(after)}
    assert not set(_rows(after)) & set(_rows(first))

    for i in range(search_pages.MAX_SEARCHES + 3):
        _page(tree, 0, chat, pattern=f"needle {i}")
    _page(tree, 0, chat, limit=search_pages.MAX_ROWS + 1)
    kept = _read_tracker[chat]["search_pages"]
    assert len(kept) <= search_pages.MAX_SEARCHES and sum(map(len, kept.values())) <= search_pages.MAX_ROWS
    assert len(_rows(_page(tree, 5, chat))) == 5  # forgotten: cut by position, as without a memory
