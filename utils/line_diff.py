"""Unified diffs that stay quick on huge edits.

difflib compares again and again when changes are many: replacing every other line of a 20k-line file took 10 s,
all after the file was written. It gets a work budget here. An edit that exceeds it is paired in O(n log n)
instead (patience diff); that diff is as valid, only sometimes longer.
"""

import difflib
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import accumulate

_NO_FINAL_NEWLINE = "\\ No newline at end of file"
_MAX_WORK = 10_000_000  # line comparisons; about a second


class _TooMuchWork(Exception):
    pass


class _Budgeted(difflib.SequenceMatcher):
    def __init__(self, old: Sequence[str], new: Sequence[str]):
        super().__init__(None, old, new)
        self._left = _MAX_WORK
        copies = self.b2j  # ty: ignore[missing-attribute] -- documented by difflib; the type stub leaves it out
        self._cost = [0, *accumulate(1 + len(copies.get(line, ())) for line in old)]

    def find_longest_match(self, alo: int = 0, ahi: int | None = None, blo: int = 0,
                           bhi: int | None = None) -> difflib.Match:
        self._left -= self._cost[-1 if ahi is None else ahi] - self._cost[alo]
        if self._left < 0:
            raise _TooMuchWork
        return super().find_longest_match(alo, ahi, blo, bhi)


def _longest_rising(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Longest chain of ``(i, j)`` pairs, given in ``i`` order, whose ``j`` rises too."""
    tails: list[int] = []
    tail_at: list[int] = []
    previous = [-1] * len(pairs)
    for n, (_, j) in enumerate(pairs):
        k = bisect_left(tails, j)
        tails[k:k + 1], tail_at[k:k + 1] = [j], [n]
        previous[n] = tail_at[k - 1] if k else -1
    chain, n = [], tail_at[-1] if tail_at else -1
    while n != -1:
        chain.append(pairs[n])
        n = previous[n]
    return chain[::-1]


def _same_lines(old: Sequence[str], new: Sequence[str], at: tuple[int, int], *, unique: bool) -> list[tuple[int, int]]:
    """Matching line numbers of two regions starting at ``at``: lines that occur once on both sides, or
    (``unique=False``) the k-th copy of each line with its k-th copy."""
    places = defaultdict(list)
    for j, line in enumerate(new):
        places[line].append(j)
    copies, seen, pairs = Counter(old), Counter(), []
    for i, line in enumerate(old):
        k, there = seen[line], places.get(line, ())
        seen[line] += 1
        if k < len(there) and (not unique or copies[line] == len(there) == 1):
            pairs.append((at[0] + i, at[1] + there[k]))
    return _longest_rising(pairs)


def _pair_lines(old: Sequence[str], new: Sequence[str]) -> list[tuple[int, int]]:
    limit = min(len(old), len(new))
    head = next((n for n in range(limit) if old[n] != new[n]), limit)
    tail = next((n for n in range(limit - head) if old[-1 - n] != new[-1 - n]), limit - head)
    old_end, new_end = len(old) - tail, len(new) - tail
    pairs = [(i, i) for i in range(head)]
    i0 = j0 = head
    anchors = _same_lines(old[head:old_end], new[head:new_end], (head, head), unique=True)
    for i1, j1 in [*anchors, *((old_end + n, new_end + n) for n in range(tail)), (len(old), len(new))]:
        pairs += _same_lines(old[i0:i1], new[j0:j1], (i0, j0), unique=False)
        pairs.append((i1, j1))
        i0, j0 = i1 + 1, j1 + 1
    return pairs[:-1]


class _Paired(difflib.SequenceMatcher):
    """difflib's grouping into hunks, over lines that are already paired."""

    def __init__(self, blocks: list[difflib.Match]):
        super().__init__(None, "", "")
        self._blocks = blocks

    def get_matching_blocks(self) -> list[difflib.Match]:
        return self._blocks


def _span(start: int, stop: int) -> str:
    size = stop - start
    return str(start + 1) if size == 1 else f"{start + 1 if size else start},{size}"


def _hunks(old: Sequence[str], new: Sequence[str]) -> list[list[tuple[str, int, int, int, int]]]:
    try:
        return list(_Budgeted(old, new).get_grouped_opcodes())
    except _TooMuchWork:
        pass
    blocks: list[list[int]] = []
    for i, j in _pair_lines(old, new):
        if blocks and i == blocks[-1][0] + blocks[-1][2] and j == blocks[-1][1] + blocks[-1][2]:
            blocks[-1][2] += 1
        else:
            blocks.append([i, j, 1])
    return list(_Paired([difflib.Match(*block) for block in (*blocks, (len(old), len(new), 0))]).get_grouped_opcodes())


def unified_diff(old: Sequence[str], new: Sequence[str], fromfile: str, tofile: str) -> list[str]:
    """``difflib.unified_diff``'s rows; only the pairing behind them is cheaper when the edit is huge."""
    rows: list[str] = []
    for group in _hunks(old, new):
        rows.append(f"@@ -{_span(group[0][1], group[-1][2])} +{_span(group[0][3], group[-1][4])} @@\n")
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                rows += [" " + line for line in old[i1:i2]]
                continue
            rows += ["-" + line for line in old[i1:i2]]
            rows += ["+" + line for line in new[j1:j2]]
    return [f"--- {fromfile}\n", f"+++ {tofile}\n", *rows] if rows else []


def diff_text(rows: Iterable[str]) -> str:
    """The rows of a unified diff as one text. A file's last line can lack a line end, which would glue the next
    row to it (``-old+new``): it gets one, and below it the marker that ``diff -u`` and ``git diff`` write."""
    # Not ``endswith("\n")``: splitlines() also ends lines at \r, \f, U+2028 and others, mid-file.
    return "".join(f"{row}\n{_NO_FINAL_NEWLINE}\n" if row.splitlines() == [row] else row for row in rows)
