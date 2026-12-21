"""Extract and rank exact identifiers for lean compaction summaries."""

import re
from collections.abc import Iterator

_FILE = re.compile(r"\b[\w./-]+/[\w.-]+\.(?:py|ts|tsx|js|rs|md|yaml|yml|json|toml|sh)\b")
_PATH_RUN = re.compile(r"[\w./-]+")
_WORD_BOUNDARY = re.compile(r"\b")


def _file_matches(text: str) -> Iterator[re.Match[str]]:
    """Skip runs without a slash and avoid retrying every boundary on a miss."""
    pos = 0
    while (slash := text.find("/", pos)) >= 0:
        left = slash
        while left > pos and (text[left - 1].isalnum() or text[left - 1] in "_.-"):
            left -= 1
        run = _PATH_RUN.match(text, slash)
        assert run is not None  # starts with a slash
        pos = run.end()
        if text.find(".", slash, pos) < 0:
            continue
        # Any later valid path in this run can extend back to the first
        # boundary: the greedy directory prefix accepts every run character.
        boundary = _WORD_BOUNDARY.search(text, left, pos)
        if boundary and (match := _FILE.match(text, boundary.start())):
            yield match


# Anchor ledger: mechanically harvested exact identifiers, no LLM, so needle facts
# (SHAs, ids, error strings) cannot be paraphrased away; also a session_search map.
_LEAN_ANCHOR_HEADING = "## Anchor Index (mechanically extracted, exact)"
_LEAN_ANCHOR_BUDGET_CHARS = 7_000
_ANCHOR_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("PRs/issues", re.compile(r"#\d{3,6}\b"), 120),
    ("commits", re.compile(r"\b[0-9a-f]{9,40}\b"), 40),
    ("branches", re.compile(r"\b(?:fix|feat|docs|refactor|chore|salvage|ent)/[A-Za-z0-9._/-]{3,60}"), 40),
    ("files", _FILE, 80),
    ("errors", re.compile(r"\b(?:[A-Z][a-zA-Z]*Error|Exception|ENOSPC|EACCES|SIGKILL|Traceback)\b[^\n]{0,90}"), 40),
    ("handles", re.compile(r"@[A-Za-z0-9-]{3,30}\b"), 40),
    ("urls", re.compile(r"https?://[^\s)\"']{10,110}"), 30),
]
_ANCHOR_NOISE = frozenset({"@teknium", "@teknium1"})  # session owner, in every transcript


def build_anchor_index(text: str) -> str:
    """Rank exact identifiers by frequency, breaking ties by recency."""
    if not text:
        return ""
    sections: list[str] = []
    used = 0
    for label, pattern, cap in _ANCHOR_PATTERNS:
        counts: dict[str, int] = {}
        last_seen: dict[str, int] = {}
        matches = _file_matches(text) if pattern is _FILE else pattern.finditer(text)
        for n, m in enumerate(matches):
            val = m.group(0).strip().rstrip(".,;:")
            if val.lower() in _ANCHOR_NOISE:
                continue
            counts[val] = counts.get(val, 0) + 1
            last_seen[val] = n
        if not counts:
            continue
        ranked = sorted(counts, key=lambda v: (-counts[v], -last_seen[v]))[:cap]
        line = f"{label}: " + ", ".join(f"{v}(x{counts[v]})" if counts[v] > 1 else v for v in ranked)
        if used + len(line) > _LEAN_ANCHOR_BUDGET_CHARS:
            break
        sections.append(line)
        used += len(line)
    if not sections:
        return ""
    return (
        "\n\n" + _LEAN_ANCHOR_HEADING + "\n"
        + "\n".join(sections)
        + "\n(Exact identifiers from the compacted region — use these verbatim, "
        "and as session_search query anchors to recover their full context.)"
    )
