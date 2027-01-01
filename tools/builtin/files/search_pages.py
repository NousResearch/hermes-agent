"""Later pages of a search: what a chat has already been shown is left out.

ripgrep walks in parallel and lists files in a different order on every run, so cutting rows
``offset..offset+limit`` out of a new run repeats some rows and never shows others. A sorted walk
would fix that but uses one thread. Instead each chat remembers the rows it was shown per search.
A later page fetches the same ``offset + limit`` rows as before and drops those: at most
``offset`` of them were shown, so a full page is always left if that many rows exist.

Kept in the chat's ``_read_tracker`` entry (a subagent has its own). Without a memory of every
earlier row (skipped offset, restart, evicted search) a page is cut by position, as ever.
"""

from __future__ import annotations

from collections import Counter
import time
from typing import Any, NamedTuple, Optional

from tools.builtin.files.models import SearchMatch, SearchResult
from tools.builtin.files.tracking import _read_tracker_lock, _task_data

MAX_SEARCHES = 4  # per chat, least recently used goes first
MAX_ROWS = 2_000  # per chat, over all its searches
# A page asked for again is repeated as it was shown for this long, unless another tool ran since:
# after that files may have changed, so its rows must turn up in the new run.
REPEAT_SECONDS = 60.0


class _Row(NamedTuple):
    key: Optional[int]  # None: the page had fewer rows than asked for
    shown: Any  # the row as the chat saw it (secrets masked); None when it was withheld
    at: float


def _rows(result: SearchResult) -> list:
    return list(result.matches or result.files or result.counts.items())


def _set_rows(result: SearchResult, rows: list) -> None:
    if result.matches:
        result.matches = rows
    elif result.files:
        result.files = rows
    else:
        result.counts = dict(rows)


def _key(row: Any) -> int:
    """Identity of a row. The text counts, so an edited line is a new row, unless it is cut: which
    part of a long line is shown can differ between runs."""
    if isinstance(row, SearchMatch):
        return hash((row.path, row.line_number, None if any(getattr(row, "dots", ())) else row.content))
    return hash(row)


class SearchPage:
    """One ``search_files`` call: ``pick`` its rows from the run, then ``finish`` with what is shown."""

    def __init__(self, task_id: str, search: tuple, offset: int, limit: int) -> None:
        self._search, self._offset, self._limit = search, offset, limit
        with _read_tracker_lock:
            task_data = _task_data(task_id)
            self._searches: dict[tuple, list[_Row]] = task_data.setdefault("search_pages", {})
            self._before = self._searches.get(search) if offset else []
            changed = task_data.get("other_tool_at", 0.0)
        self.follows = self._before is not None and offset <= len(self._before)
        asked = (self._before or [])[offset:offset + limit]
        oldest = max(changed, time.monotonic() - REPEAT_SECONDS)
        self._repeat = asked if all(row.at > oldest for row in asked) else []
        self._again = {row.key for row in asked} if not self._repeat else set()
        self._picked: list = []

    def pick(self, result: SearchResult) -> None:
        """Reduce a run of the first ``offset + limit`` rows to this page's new ones."""
        before = self._before or []
        shown = Counter(row.key for row in (before if self._repeat else before[:self._offset]))
        new = []
        for row in _rows(result):
            key = _key(row)
            if shown[key] > 0:
                shown[key] -= 1
            else:
                new.append(row)
        new.sort(key=lambda row: _key(row) not in self._again)
        room = self._limit - sum(row.key is not None for row in self._repeat)
        result.truncated = result.truncated or len(new) > room
        _set_rows(result, new[:room])

    def note(self, result: SearchResult) -> None:
        """Keep the page's rows before blocked ones are removed and secrets masked."""
        self._picked = [(_key(row), row) for row in _rows(result)]

    def finish(self, result: SearchResult) -> int:
        """Put repeated rows back and remember the page; returns how many repeated rows are withheld."""
        if not self.follows or (result.error and self._offset):
            return 0
        now = time.monotonic()
        alive = {id(m) for m in result.matches} | set(result.files) | set(result.counts.items())
        page = [row for row in self._repeat if row.key is not None]
        withheld = sum(row.shown is None for row in page)
        for key, row in self._picked:
            kept = (id(row) if isinstance(row, SearchMatch) else row) in alive
            if kept and isinstance(row, SearchMatch):
                row = SearchMatch(row.path, row.line_number, row.content)
            page.append(_Row(key, row if kept else None, now))
        if self._repeat:
            back = [row.shown for row in page if row.shown is not None]
            result.matches = [row for row in back if isinstance(row, SearchMatch)]
            result.files = [row for row in back if isinstance(row, str)]
            result.counts = dict(row for row in back if isinstance(row, tuple))
        page += [_Row(None, None, now)] * (self._limit - len(page))
        before = self._before or []
        rows = before[:self._offset] + page + (before[self._offset + self._limit:] if self._repeat else [])
        with _read_tracker_lock:
            if self._offset and self._searches.get(self._search) is not before:
                return withheld  # a parallel call moved this search on: keep its memory
            self._searches.pop(self._search, None)
            self._searches[self._search] = rows
            while len(self._searches) > MAX_SEARCHES or sum(map(len, self._searches.values())) > MAX_ROWS:
                del self._searches[next(iter(self._searches))]
        return withheld
