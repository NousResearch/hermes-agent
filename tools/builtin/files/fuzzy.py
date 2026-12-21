#!/usr/bin/env python3
"""Fuzzy find-and-replace for LLM-generated edits.

An ordered chain of increasingly permissive strategies (``STRATEGIES``) lets
whitespace, indentation, escaping and Unicode drift in tool-call arguments
still land on the intended region::

    new_content, match_count, strategy, error = fuzzy_find_and_replace(
        content, old_string, new_string, replace_all=False)
"""

import bisect
import json
import logging
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Callable, Iterable, Optional

from tools.builtin.files.masks import HIDDEN_VALUE_PREFIX, ShownLines, hidden_value_error
from tools.builtin.files.models import _with_local_line_endings

logger = logging.getLogger(__name__)

Span = tuple[int, int]
# False, True, or True with an explicit kept-line pairing (see fuzzy_find_and_replace).
KeepEndings = bool | list[Optional[int]]

IDENTICAL_STRINGS_ERROR = (
    "No edit was applied because old_string and new_string are identical. "
    "Provide the existing text to replace in old_string and the changed "
    "replacement text in new_string.")

NO_MATCH_ERROR = "Could not find a match for old_string in the file"

UNICODE_MAP = {
    "\u201c": '"', "\u201d": '"',  # smart double quotes
    "\u2018": "'", "\u2019": "'",  # smart single quotes
    "\u2014": "--", "\u2013": "-",  # em/en dashes
    "\u2026": "...", "\u00a0": " ",  # ellipsis and non-breaking space
    "\u2212": "-",  # typographic minus (math/scientific docs)
    # Space-separator family (Zs): otherwise such files fall to the similarity fallback.
    "\u2000": " ", "\u2001": " ", "\u2002": " ", "\u2003": " ",
    "\u2004": " ", "\u2005": " ", "\u2006": " ", "\u2007": " ",
    "\u2008": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ",
    "\u205f": " ", "\u3000": " "}


def _unicode_normalize(text: str) -> str:
    """Map typographic Unicode variants to ASCII equivalents."""
    for char, repl in UNICODE_MAP.items():
        text = text.replace(char, repl)
    return text


# ── Position helpers ─────────────────────────────────────────────────────

def _calculate_line_positions(content_lines: list[str], start_line: int,
                              end_line: int, content_length: int) -> Span:
    """Character span covering ``content_lines[start_line:end_line]`` (end exclusive)."""
    start_pos = sum(len(line) + 1 for line in content_lines[:start_line])
    end_pos = sum(len(line) + 1 for line in content_lines[:end_line]) - 1
    return start_pos, min(content_length, end_pos)


def _window_spans(content: str, content_lines: list[str], n: int,
                  accept: Callable[[int], bool]) -> list[Span]:
    """Spans of every ``n``-line window starting at ``i`` for which ``accept(i)``."""
    return [
        _calculate_line_positions(content_lines, i, i + n, len(content))
        for i in range(len(content_lines) - n + 1) if accept(i)]


def _match_transformed_lines(content: str, pattern: str,
                             transform: Callable[[list[str]], list[str]]) -> list[Span]:
    """Match ``pattern`` against ``content`` after applying ``transform`` to each line block."""
    content_lines = content.split('\n')
    pattern_norm = transform(pattern.split('\n'))
    n = len(pattern_norm)
    return _window_spans(content, content_lines, n,
                         lambda i: transform(content_lines[i:i + n]) == pattern_norm)


def _strip_boundary(lines: list[str]) -> list[str]:
    """Strip whitespace on the first and last lines only."""
    lines = list(lines)
    lines[0] = lines[0].strip()
    if len(lines) > 1:
        lines[-1] = lines[-1].strip()
    return lines


def _build_orig_to_norm_map(original: str) -> list[int]:
    """Map each original index to its index in ``_unicode_normalize(original)``
    (replacements can expand one char into several). Length ``len(original)+1``;
    the last entry is a sentinel one past the final character."""
    result: list[int] = []
    norm_pos = 0
    for char in original:
        result.append(norm_pos)
        repl = UNICODE_MAP.get(char)
        norm_pos += len(repl) if repl is not None else 1
    result.append(norm_pos)
    return result


def _invert_norm_map(orig_to_norm: list[int]) -> dict[int, int]:
    """norm_pos -> first original position mapping to it."""
    inverted: dict[int, int] = {}
    for orig_pos, norm_pos in enumerate(orig_to_norm[:-1]):
        inverted.setdefault(norm_pos, orig_pos)
    return inverted


def _norm_end_to_orig(orig_to_norm: list[int], orig_start: int, norm_end: int) -> int:
    """Walk from ``orig_start`` until the mapped position reaches ``norm_end``."""
    orig_len = len(orig_to_norm) - 1
    orig_end = orig_start
    while orig_end < orig_len and orig_to_norm[orig_end] < norm_end:
        orig_end += 1
    return orig_end


def _map_positions_norm_to_orig(orig_to_norm: list[int], norm_matches: list[Span]) -> list[Span]:
    """Convert spans in the normalised string to original-string spans."""
    norm_to_orig_start = _invert_norm_map(orig_to_norm)
    results: list[Span] = []
    for norm_start, norm_end in norm_matches:
        if norm_start in norm_to_orig_start:
            orig_start = norm_to_orig_start[norm_start]
            results.append((orig_start, _norm_end_to_orig(orig_to_norm, orig_start, norm_end)))
    return results


def _map_normalized_positions(original: str, normalized: str,
                              normalized_matches: list[Span]) -> list[Span]:
    """Best-effort span mapping for ``[ \\t]+`` -> ``' '`` whitespace collapsing."""
    orig_to_norm = []  # orig_to_norm[i] = position in normalized
    orig_idx = norm_idx = 0
    while orig_idx < len(original) and norm_idx < len(normalized):
        if original[orig_idx] == normalized[norm_idx]:
            orig_to_norm.append(norm_idx)
            orig_idx += 1
            norm_idx += 1
        elif original[orig_idx] in ' \t' and normalized[norm_idx] == ' ':
            # Collapsed run: advance norm_idx only once the run is consumed.
            orig_to_norm.append(norm_idx)
            orig_idx += 1
            if orig_idx < len(original) and original[orig_idx] not in ' \t':
                norm_idx += 1
        else:
            # Extra whitespace in original, or a mismatch normalization should
            # never produce — either way, pin to the current norm_idx.
            orig_to_norm.append(norm_idx)
            orig_idx += 1
    orig_to_norm.extend([len(normalized)] * (len(original) - orig_idx))

    norm_to_orig_start = {}
    norm_to_orig_end = {}
    for orig_pos, norm_pos in enumerate(orig_to_norm):
        norm_to_orig_start.setdefault(norm_pos, orig_pos)
        norm_to_orig_end[norm_pos] = orig_pos

    original_matches = []
    for norm_start, norm_end in normalized_matches:
        if norm_start in norm_to_orig_start:
            orig_start = norm_to_orig_start[norm_start]
        else:
            orig_start = min(i for i, n in enumerate(orig_to_norm) if n >= norm_start)
        if norm_end - 1 in norm_to_orig_end:
            orig_end = norm_to_orig_end[norm_end - 1] + 1
        else:
            orig_end = orig_start + (norm_end - norm_start)
        # Absorb trailing collapsed whitespace only when the normalized match
        # itself ended in a space; otherwise the first whitespace after the
        # match is a word boundary that must survive.
        if norm_end < len(normalized) and normalized[norm_end - 1] == ' ':
            while orig_end < len(original) and original[orig_end] in ' \t':
                orig_end += 1
        original_matches.append((orig_start, min(orig_end, len(original))))
    return original_matches


# ── Omitted blank lines ──────────────────────────────────────────────────

_BLANK_LINE = re.compile(r"(?:\n|\r(?!\n))[^\S\r\n]*(?=[\r\n])")
OMITTED_BLANK_LINE_ERROR = (
    "The matched text contains blank lines that the search text leaves out, and it is not certain where "
    "they belong in the replacement. Nothing was changed. Re-read the block and include its blank lines in "
    "old_string and new_string (in a patch hunk: as context lines holding a single space).")


def _omits_blank_line(region: str, old_string: str) -> bool:
    """Whether any whitespace run of ``region`` has more blank lines than the same run of ``old_string``."""
    runs = zip(re.findall(r"\s+", region), re.findall(r"\s+", old_string))
    return any(len(_BLANK_LINE.findall(ours)) > len(_BLANK_LINE.findall(shown)) for ours, shown in runs)


def _rows(text: str) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """``([(line, blank lines above it)], trailing blank lines)`` for the non-blank lines of ``text``."""
    rows: list[tuple[str, list[str]]] = []
    blanks: list[str] = []
    for line in text.split("\n"):
        if line.strip():
            rows.append((line, blanks))
            blanks = []
        else:
            blanks.append(line)
    return rows, blanks


def _keep_blank_lines(region: str, old_string: str, new_string: str) -> Optional[str]:
    """``new_string`` plus the blank lines of ``region`` that ``old_string`` left out; None when their
    place is not certain. A gap is placed between the same two lines when that pair is unique in both
    strings, or at the same line number when the line count is unchanged and a neighbour is too."""
    if "\r" in old_string + new_string:
        return None
    (ours, _), (old, _), (new, tail) = map(_rows, (region.replace("\r\n", "\n"), old_string, new_string))
    if [line.split() for line, _ in ours] != [line.split() for line, _ in old]:
        return None  # wrapped differently: there is no line to put the gap next to

    def spots(rows: list[tuple[str, list[str]]], k: int) -> list[int]:
        return [j for j in range(1, len(rows)) if (rows[j - 1][0], rows[j][0]) == (old[k - 1][0], old[k][0])]

    for k in range(1, len(ours)):
        kept, shown = ours[k][1], old[k][1]
        if len(kept) <= len(shown):
            continue
        found = spots(new, k)
        if len(new) == len(old) and (k in found or not found and (
                new[k - 1][0] == old[k - 1][0] or new[k][0] == old[k][0])):
            at = k
        elif len(found) == len(spots(old, k)) == 1:
            at = found[0]
        else:
            return None
        line, asked = new[at]
        if len(asked) < len(shown):
            return None  # the edit removes blank lines here, but not the ones the file has
        if len(kept) > len(asked):
            new[at] = (line, kept)
    return "\n".join([row for line, blanks in new for row in (*blanks, line)] + tail)


# ── Strategies ───────────────────────────────────────────────────────────
# Each takes ``(content, pattern)`` and returns ``(start, end)`` spans in the
# ORIGINAL content.

def _strategy_exact(content: str, pattern: str) -> list[Span]:
    """Strategy 1: exact, non-overlapping occurrences (str.replace semantics —
    overlapping spans would corrupt the file under replace_all)."""
    # A bare LF also matches CRLF: models usually send LF. Otherwise a CRLF copy is only seen by
    # looser strategies that ignore indentation, or is hidden by an LF copy. An explicit CRLF in
    # the pattern still matches only CRLF.
    literal = re.escape(pattern)
    if "\n" in pattern and "\r\n" in content:
        # Only promote whole rows. A suffix could otherwise outrank the intended line or bypass reindentation.
        block = r"\r?\n".join(map(re.escape, re.split(r"(?<!\r)\n", pattern)))
        end = "" if pattern.endswith("\n") else r"(?=\r?\n|\Z)"
        start = "" if pattern.startswith(("\n", "\r\n")) else "^"
        literal = rf"{literal}|(?m:{start}{block}{end})"
    return [m.span() for m in re.finditer(literal, content)]


def _strategy_line_trimmed(content: str, pattern: str) -> list[Span]:
    """Strategy 2: strip each line before comparing."""
    return _match_transformed_lines(content, pattern, lambda ls: [l.strip() for l in ls])


def _strategy_whitespace_normalized(content: str, pattern: str) -> list[Span]:
    """Strategy 3: collapse runs of spaces/tabs to a single space."""
    def normalize(s):
        return re.sub(r'[ \t]+', ' ', s)

    content_normalized = normalize(content)
    matches_in_normalized = _strategy_exact(content_normalized, normalize(pattern))
    if not matches_in_normalized:
        return []
    return _map_normalized_positions(content, content_normalized, matches_in_normalized)


def _strategy_whitespace_collapsed(content: str, pattern: str) -> list[Span]:
    """Hard-wrapped text: every whitespace run (line breaks included) equals one space,
    every other character must match exactly. A span covers exactly its matched characters and
    whole runs, so the bytes around it (CRLF, tabs, trailing spaces) survive the replacement.
    A pattern with leading/trailing whitespace is declined: its boundary run would swallow the
    file's whole run there (a trailing ``\\n`` would eat the next line's indentation)."""
    if pattern != pattern.strip():
        return []
    matches = _strategy_exact(re.sub(r'\s+', ' ', content), re.sub(r'\s+', ' ', pattern))
    if not matches:  # the common miss stays two C-level passes: no per-character mapping
        return []
    run_starts: list[int] = []  # normalized index of each multi-char run
    shrunk = [0]  # characters collapsed away before run k
    for run in re.finditer(r'\s{2,}', content):
        run_starts.append(run.start() - shrunk[-1])
        shrunk.append(shrunk[-1] + len(run.group()) - 1)

    def to_original(norm_pos: int) -> int:  # runs strictly before norm_pos are fully behind it
        return norm_pos + shrunk[bisect.bisect_left(run_starts, norm_pos)]

    return [(to_original(start), to_original(end)) for start, end in matches]


def _strategy_indentation_flexible(content: str, pattern: str) -> list[Span]:
    """Strategy 4: ignore leading indentation entirely."""
    return _match_transformed_lines(content, pattern, lambda ls: [l.lstrip() for l in ls])


def _strategy_escape_normalized(content: str, pattern: str) -> list[Span]:
    """Strategy 5: treat literal ``\\n``/``\\t``/``\\r`` in the pattern as control chars."""
    pattern_unescaped = pattern.replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r')
    if pattern_unescaped == pattern:
        return []
    return _strategy_exact(content, pattern_unescaped)


def _strategy_trimmed_boundary(content: str, pattern: str) -> list[Span]:
    """Strategy 6: strip whitespace on the first and last lines only."""
    return _match_transformed_lines(content, pattern, _strip_boundary)


def _strategy_unicode_normalized(content: str, pattern: str) -> list[Span]:
    """Strategy 7: exact match after Unicode->ASCII normalisation of both sides."""
    return _match_unicode_normalized(content, pattern, _strategy_exact)


def _strategy_unicode_line_trimmed(content: str, pattern: str) -> list[Span]:
    """Strategy 7, second pass: line-trimmed match after the same normalisation."""
    return _match_unicode_normalized(content, pattern, _strategy_line_trimmed)


def _match_unicode_normalized(content: str, pattern: str,
                              match: Callable[[str, str], list[Span]]) -> list[Span]:
    norm_pattern = _unicode_normalize(pattern)
    norm_content = _unicode_normalize(content)
    if norm_content == content and norm_pattern == pattern:
        return []
    norm_matches = match(norm_content, norm_pattern)
    if not norm_matches:
        return []
    return _map_positions_norm_to_orig(_build_orig_to_norm_map(content), norm_matches)


def _strategy_block_anchor(content: str, pattern: str) -> list[Span]:
    """Strategy 8: anchor on first+last lines, similarity-score the middle."""
    pattern_lines = _unicode_normalize(pattern).split('\n')
    if len(pattern_lines) < 2:
        return []
    first_line = pattern_lines[0].strip()
    last_line = pattern_lines[-1].strip()
    n = len(pattern_lines)

    # Match on normalized lines; compute offsets from the ORIGINAL lines so
    # multi-char expansions (em-dash -> '--') don't shift positions.
    norm_content_lines = _unicode_normalize(content).split('\n')
    potential_matches = {
        i for i in range(len(norm_content_lines) - n + 1)
        if norm_content_lines[i].strip() == first_line
        and norm_content_lines[i + n - 1].strip() == last_line}
    # Looser thresholds (0.10/0.30) matched unrelated blocks; these are the safe floor.
    threshold = 0.50 if len(potential_matches) == 1 else 0.70
    pattern_middle = '\n'.join(pattern_lines[1:-1])

    def similar(i: int) -> bool:
        if i not in potential_matches:
            return False
        if n <= 2:
            return True
        content_middle = '\n'.join(norm_content_lines[i + 1:i + n - 1])
        return SequenceMatcher(None, content_middle, pattern_middle).ratio() >= threshold

    return _window_spans(content, content.split('\n'), n, similar)


def _strategy_context_aware(content: str, pattern: str) -> list[Span]:
    """Strategy 9 (last resort): anchored per-line similarity, every non-blank line >= 0.80.
    The anchor pre-filter bounds the scan; the all-lines rule stops coincidental matches."""
    pattern_lines = pattern.split('\n')
    content_lines = content.split('\n')
    n = len(pattern_lines)
    if n > len(content_lines):
        return []
    first_pat = pattern_lines[0].strip()
    last_pat = pattern_lines[-1].strip()

    def _sim(a: str, b: str) -> float:
        # Even perfect containment cannot meet 0.80 unless 2*min/(a+b) >= 0.8.
        if 3 * min(len(a), len(b)) < 2 * max(len(a), len(b)):
            return 0.0
        return 1.0 if a == b else SequenceMatcher(None, a, b).ratio()

    def accept(i: int) -> bool:
        block_lines = content_lines[i:i + n]
        if _sim(first_pat, block_lines[0].strip()) < 0.80:
            return False
        if _sim(last_pat, block_lines[-1].strip()) < 0.80:
            return False
        return all(
            not p_line.strip() or _sim(p_line.strip(), c_line.strip()) >= 0.80
            for p_line, c_line in zip(pattern_lines, block_lines))

    return _window_spans(content, content_lines, n, accept)


# Ordered chain: precise strategies first, similarity-based last.
STRATEGIES: list[tuple[str, Callable[[str, str], list[Span]]]] = [
    ("exact", _strategy_exact),
    ("line_trimmed", _strategy_line_trimmed),
    ("whitespace_normalized", _strategy_whitespace_normalized),
    ("indentation_flexible", _strategy_indentation_flexible),
    ("escape_normalized", _strategy_escape_normalized),
    ("trimmed_boundary", _strategy_trimmed_boundary),
    ("unicode_normalized", _strategy_unicode_normalized),
    ("unicode_normalized", _strategy_unicode_line_trimmed),
    ("whitespace_collapsed", _strategy_whitespace_collapsed),
    ("block_anchor", _strategy_block_anchor),
    ("context_aware", _strategy_context_aware)]

# Matches from these only *approximately* resemble old_string — fine for one
# unique replacement, never safe under replace_all.
SIMILARITY_STRATEGIES = frozenset({"block_anchor", "context_aware"})
_PRECISE_STRATEGIES = [entry for entry in STRATEGIES if entry[0] not in SIMILARITY_STRATEGIES]
_SIMILARITY_TIER = [entry for entry in STRATEGIES if entry[0] in SIMILARITY_STRATEGIES]
_WHOLE_LINE_STRATEGIES = [entry for entry in STRATEGIES if entry[0] == "line_trimmed"]
_LINE_WINDOW_STRATEGIES = frozenset({
    _strategy_line_trimmed, _strategy_indentation_flexible, _strategy_trimmed_boundary,
    _strategy_unicode_line_trimmed})


def _find_spans(strategy: Callable[[str, str], list[Span]], content: str, old_string: str) -> list[Span]:
    """``strategy``'s spans, reading a trailing newline of ``old_string`` as its last line's end.

    The line-window strategies split on newlines, so they would read it as one more, blank, line
    and miss every copy not followed by one. The others need a real newline and would miss a copy
    on a last line that has none. The similarity strategies keep the stricter reading: matching
    more loosely, a re-sent edit would land on a line that only resembles the one it replaced."""
    if not old_string.endswith("\n") or strategy in (_strategy_block_anchor, _strategy_context_aware):
        return strategy(content, old_string)
    size, terminated = len(content), content.endswith("\n")
    if strategy in _LINE_WINDOW_STRATEGIES:
        return [(start, min(end + 1, size)) for start, end in strategy(content, old_string[:-1])
                if end < size or not terminated]
    if terminated:
        return strategy(content, old_string)
    spans = [(start, min(end, size)) for start, end in strategy(content + "\n", old_string)
             if end <= size or not content[content.rfind("\n", 0, start) + 1:start].strip()]
    if strategy is _strategy_exact and len(spans) == 1 and spans[0][1] == size and content[:spans[0][0]].endswith(
            (" ", "\t")):
        return []  # the only copy, sent without its indentation: line_trimmed also re-indents added lines
    return spans


def boundary_note(strategies: Iterable[Optional[str]], target: str = "old_string's",
                  where: str = "") -> Optional[str]:
    """The note for an edit whose span was found by a similarity strategy, else None.

    Those strategies accept a window whose lines only resemble the search text, so the spliced span
    can land a line off (observed: a duplicated closing delimiter just outside the intended region).
    The normalizing strategies still match every line, so their boundaries are exact; they fire on
    routine edits (e.g. missing base indentation), where a note would teach the model to ignore it.
    Post-write verification cannot catch a shifted span: it only confirms the new content landed.
    """
    used = list(dict.fromkeys(s for s in strategies if s in SIMILARITY_STRATEGIES))
    if not used:
        return None
    return (
        f"Non-exact match (strategy: {', '.join(used)}){where}. The edit span was located "
        f"approximately, not matched to {target} literal boundaries — review the diff below to "
        "confirm the change landed exactly where intended (a shifted boundary can duplicate or "
        "drop a line just outside the edited region)."
    )


# ── Orchestrator ─────────────────────────────────────────────────────────

def is_already_applied(content: str, old_string: str, new_string: str, error: Optional[str] = None) -> bool:
    """True when the edit is already present (re-sent edit -> success-shaped no-op).
    Conservative: new_string non-trivial (>= 8 chars) and present EXACTLY; old_string gone.
    ``error``: a match refused over blank lines or a hidden value may still hold the old text, so
    new_string elsewhere in the file says nothing about it."""
    if error == OMITTED_BLANK_LINE_ERROR or (error and error.startswith(HIDDEN_VALUE_PREFIX)):
        return False
    if not new_string or len(new_string.strip()) < 8 or new_string not in content:
        return False
    return old_string == new_string or old_string not in content


def _matched_regions(content: str, matches: list[Span]) -> str:
    return "".join(content[start:end] for start, end in matches)


def _format_match_locations(content: str, matches: list[Span], cap: int = 5, path: str = "") -> str:
    """Render up to ``cap`` match positions as 'L<line>: <snippet>' rows, secrets hidden before the cut."""
    rows = []
    line_numbers = [content.count("\n", 0, start) + 1 for start, _end in matches[:cap]]
    shown = ShownLines(content.split("\n"), path, content).some(number - 1 for number in line_numbers)
    for line_no in line_numbers:
        snippet = shown[line_no - 1].strip()
        if len(snippet) > 80:
            snippet = snippet[:77] + "..."
        rows.append(f"  L{line_no}: {snippet}")
    extra = len(matches) - cap
    if extra > 0:
        rows.append(f"  ... and {extra} more")
    return "\n".join(rows)


def fuzzy_find_and_replace(content: str, old_string: str, new_string: str,
                           replace_all: bool = False, *, path: str = "",
                           correction_notes: Optional[list[str]] = None,
                           keep_line_endings: bool = False,
                           kept_lines: Optional[list[Optional[int]]] = None) -> tuple[str, int, Optional[str], Optional[str]]:
    """Find and replace via the strategy chain.

    Returns ``(new_content, match_count, strategy_name, error)``; on failure
    ``(content, 0, None, error)``. Successful escape corrections append their
    explanation to ``correction_notes`` when supplied by a tool caller.
    ``keep_line_endings`` (callers writing the result to disk): each replacement takes
    the endings of the lines it replaces; every byte outside the matches is kept.
    ``kept_lines``: per ``new_string`` line, the ``old_string`` line it keeps verbatim
    (None for a new line), so repeated lines keep their own endings.
    ``path``: the file's path, which decides what read_file hides in it.
    """
    if not old_string:
        # Actionable recovery text: a terse "cannot be empty" leaves the model
        # re-sending the identical call until the loop detector kills the run
        # (upstream report: cline/cline#13970 — Kimi K3 looped on old_text: null).
        return content, 0, None, (
            "old_string is empty — nothing to match. Set old_string to the exact "
            "existing text the replacement should replace (read the file first if "
            "unsure). To create a new file or fully rewrite one, use write_file "
            "instead. Do not re-send this call unchanged.")
    if not old_string.strip():
        # Whitespace-only anchors match trivially and mass-replace or
        # ambiguity-error; never meaningful.
        return content, 0, None, (
            "old_string is only whitespace — provide non-blank text to match. Set it "
            "to the exact existing text the replacement should replace (read the file "
            "first if unsure). Do not re-send this call unchanged.")
    # All consumers, including validation and approval previews, must use the
    # same correction policy before a fuzzy strategy can match ambiguous text.
    from tools.builtin.files.escapes import AmbiguousEscapeDriftError, maybe_correct_escape_drift
    try:
        old_string, new_string, correction_note = maybe_correct_escape_drift(old_string, new_string, content)
    except AmbiguousEscapeDriftError as exc:
        return content, 0, None, str(exc)
    if old_string == new_string:
        return content, 0, None, IDENTICAL_STRINGS_ERROR

    # A raw precise match wins (the file may really hold `N|` text). Otherwise a read_file
    # gutter paste, a single numbered line included, is stripped BEFORE any similarity
    # strategy sees it: a `41|` prefix barely moves per-line similarity, so context_aware
    # would accept the raw paste and write the prefixes into the file.
    keep = kept_lines if keep_line_endings and kept_lines is not None else keep_line_endings
    result = _run_strategy_chain(content, old_string, new_string, replace_all, _PRECISE_STRATEGIES, keep, path=path)
    if result is None:
        result = _canonical_form_retry(content, old_string, new_string, replace_all, keep, path)
    stripped = None if result else _gutter_stripped_old(content, old_string)
    if result is None and stripped is not None:
        result = _gutter_recovery(content, *stripped, new_string, replace_all, correction_notes, keep, path)
    # A numeric first column can identify a record. Neither a similar line nor
    # matching surrounding lines prove that a missing record is the intended one.
    elif result is None and not re.search(r'(?m)^[ \t]*[0-9]+[\t,|]', old_string):
        result = _run_strategy_chain(content, old_string, new_string, replace_all, _SIMILARITY_TIER, keep,
                                     path=path)
    if result is None:
        _note_edit_match(None, "no_match")
        sent = stripped[0] if stripped else old_string  # the masked view has no line numbers
        return content, 0, None, hidden_value_error(sent, content, path) or NO_MATCH_ERROR + (
            GUTTER_MISS_SUFFIX if stripped is not None else "")
    if result[3] is None and correction_note and correction_notes is not None:
        correction_notes.append(correction_note)
    return result


def _continues_character(text: str, index: int) -> bool:
    """Whether ``text[index]`` belongs to the character before it: a combining mark, or a Hangul vowel
    or final jamo (these join their syllable but have combining class 0)."""
    char = text[index:index + 1]
    return bool(char) and (unicodedata.category(char).startswith("M")
                           or "\u1160" <= char <= "\u11ff" or "\ud7b0" <= char <= "\ud7ff")


def _canonical_form_retry(content: str, old_string: str, new_string: str, replace_all: bool,
                          keep_line_endings: KeepEndings, path: str = "") -> Optional[tuple]:
    """Retry the precise chain with both strings in the other Unicode canonical form.

    Models emit composed (NFC) text, but files saved on macOS or by some editors hold
    decomposed (NFD) text: Hangul, Vietnamese and accented Latin then never compare equal
    and the edit misses or lands on the similarity tier. Converting ``new_string`` the same
    way keeps the file in the form it already uses. Only text wholly in the other form converts
    without loss: normalizing also replaces some characters for good (U+212A KELVIN SIGN with K, a
    CJK compatibility ideograph with its unified one), so anything else is written as sent.
    In decomposed text one letter can start another (``하`` in ``한``, ``â`` in ``ấ``), so only
    matches made of whole characters count.
    """
    for form, other in (("NFC", "NFD"), ("NFD", "NFC")):
        old = unicodedata.normalize(form, old_string)
        if old != old_string:
            new = unicodedata.normalize(form, new_string) if unicodedata.is_normalized(other, new_string) else new_string
            result = _run_strategy_chain(content, old, new, replace_all, _PRECISE_STRATEGIES, keep_line_endings,
                                         whole_characters=True, path=path)
            if result is not None:
                return result
    return None


def _run_strategy_chain(content: str, old_string: str, new_string: str, replace_all: bool,
                        strategies: list[tuple[str, Callable[[str, str], list[Span]]]],
                        keep_line_endings: KeepEndings = False, whole_characters: bool = False,
                        path: str = "") -> Optional[tuple]:
    """Apply the first strategy in ``strategies`` that matches; None when none does. ``whole_characters``
    drops matches that cut a character in two; when only those exist the edit is a miss, not left to a
    looser strategy that would land on the same text."""
    # V4A hunks (explicit kept_lines) are joined rows: there a trailing newline is a real blank row.
    joined_rows = isinstance(keep_line_endings, list)
    cut_character = False
    for strategy_name, strategy_fn in strategies:
        matches = (strategy_fn(content, old_string) if joined_rows
                   else _find_spans(strategy_fn, content, old_string))
        if whole_characters and matches:
            matches = [(start, end) for start, end in matches
                       if not _continues_character(content, start) and not _continues_character(content, end)]
            cut_character = cut_character or not matches
        if not matches:
            continue

        if strategy_name in SIMILARITY_STRATEGIES:  # only these can take a mask for the value it hides
            if hidden := hidden_value_error(old_string, content, path, spans=matches):
                _note_edit_match(None, "no_match")
                return content, 0, None, hidden
        if strategy_name == "whitespace_collapsed":
            regions = [content[start:end] for start, end in matches]
            if any(_omits_blank_line(region, old_string) for region in regions):
                # Decide for the whole edit: filtering spans could redirect it to another block or a weaker strategy.
                landed = _strategy_exact(content, new_string)  # a re-sent edit: rewrite the region as it is
                kept = {region if any(s <= start and end <= e for s, e in landed)
                        else _keep_blank_lines(region, old_string, new_string)
                        for region, (start, end) in zip(regions, matches)}
                if None in kept or len(kept) > 1 or (len(matches) > 1 and not replace_all):
                    return content, 0, None, OMITTED_BLANK_LINE_ERROR
                new_string = kept.pop() or ""
                keep_line_endings = keep_line_endings is not False  # kept_lines indexes the shorter old_string
        if len(matches) > 1 and not replace_all:
            _note_edit_match(None, "ambiguous")
            try:
                locations = f" Matches:\n{_format_match_locations(content, matches, path=path)}"
            except Exception:  # the lines could not be cleared of secrets: the count alone has to do
                logger.exception("patch: could not hide secrets in the list of matches")
                locations = ""
            return content, 0, None, (
                f"Found {len(matches)} matches for old_string. "
                f"Provide more context to make it unique, or use replace_all=True.{locations}")
        if replace_all and len(matches) > 1 and strategy_name in SIMILARITY_STRATEGIES:
            _note_edit_match(None, "ambiguous")
            return content, 0, None, (
                f"Found {len(matches)} approximate matches via the "
                f"'{strategy_name}' strategy; replace_all only applies to exact "
                f"matches. Provide the precise text (whitespace included) so an "
                f"exact/line-trimmed match can be made.")
        # Line windows can overlap (repeated rows). Splicing both would duplicate text, so take
        # them left to right like str.replace. Counted above first: overlaps are still ambiguous.
        taken = 0
        matches = [(start, taken := end) for start, end in sorted(matches) if start >= taken]

        # Non-exact matches came through some normalization, so new_string may
        # carry serialization drift the file doesn't have.
        if strategy_name != "exact":
            drift_err = _detect_escape_drift(content, matches, old_string, new_string)
            if drift_err:
                return content, 0, None, drift_err

        effective_new = _maybe_unescape_new_string(new_string, content, matches, old_string)
        new_content = _apply_replacements(
            content, matches, effective_new,
            old_string=old_string if strategy_name != "exact" else None,
            unicode_plan=(_unicode_edit_plan(old_string, effective_new)
                          if strategy_name == "unicode_normalized" else None),
            keep_line_endings=keep_line_endings,
            whole_lines=old_string.endswith("\n") and not joined_rows,
            keep_unchanged_lines=strategy_name in _LINE_ALIGNED_STRATEGIES)
        _note_edit_match(strategy_name)
        return new_content, len(matches), strategy_name, None
    if cut_character:
        _note_edit_match(None, "no_match")
        return content, 0, None, NO_MATCH_ERROR
    return None


# ── read_file gutter recovery ────────────────────────────────────────────

_GUTTER_LINE = re.compile(r"^(\d+)\|", re.MULTILINE)
GUTTER_STRIPPED_NOTE = (
    "old_string carried read_file's line-number prefixes (`N|`); they were stripped "
    "before matching. Send file text without the `N|` gutter next time.")
GUTTER_NEW_STRING_ERROR = (
    "old_string looks like read_file output with its `N|` line-number prefixes, but "
    "new_string's `N|` prefixes are not a clean read_file gutter (missing on some non-blank "
    "lines, or not numbered consecutively), so the intended replacement text is ambiguous. "
    "Resend both strings without any `N|` prefixes.")
GUTTER_MISS_SUFFIX = (
    " (its read_file `N|` line-number prefixes were stripped first; only an exact or "
    "whitespace-tolerant match of the remaining text is accepted)")


def _strip_line_number_gutter(text: str, min_numbered: int = 2) -> Optional[str]:
    """``text`` minus a read_file ``N|`` gutter, or None when it is not a verbatim paste.

    Mirrors the write_file guard's signature but stricter: EVERY non-blank line carries
    the gutter, there are at least ``min_numbered``, and the numbers run strictly
    consecutively (blank lines may lose their prefix in a re-paste but still consume a number).
    """
    stripped: list[str] = []
    expected: Optional[int] = None
    numbered = 0
    for line in text.split("\n"):
        match = _GUTTER_LINE.match(line)
        if match is None and line.strip():
            return None
        if match is not None:
            if expected is not None and int(match.group(1)) != expected:
                return None
            expected, numbered = int(match.group(1)), numbered + 1
            line = line[match.end():]
        if expected is not None:
            expected += 1
        stripped.append(line)
    return "\n".join(stripped) if numbered >= min_numbered else None


def _gutter_stripped_old(content: str, old_string: str) -> Optional[tuple[str, list]]:
    """``(old_string minus a read_file gutter, strategies allowed to match it)``; None when
    it has none, strips to whitespace (an anchor matching every line break), or the file
    itself has gutter-shaped lines (the pipes may be real content there).

    A single numbered line is only matched as a whole line: a bare `2|4` stripped to `4`
    must not land inside `a = 4`.
    """
    stripped_old = _strip_line_number_gutter(old_string, min_numbered=1)
    if stripped_old is None or not stripped_old.strip() or _GUTTER_LINE.search(content):
        return None
    if _strip_line_number_gutter(old_string) is None:
        return stripped_old, _WHOLE_LINE_STRATEGIES
    return stripped_old, _PRECISE_STRATEGIES


def _gutter_recovery(content: str, stripped_old: str, strategies: list, new_string: str,
                     replace_all: bool, correction_notes: Optional[list[str]],
                     keep_line_endings: KeepEndings = False, path: str = "") -> Optional[tuple]:
    """Match a gutter-stripped old_string; None when no precise strategy matches.

    Only the exact/normalizing strategies may match the stripped text: a similarity
    match of a guessed anchor is how an edit lands on the wrong region.
    """
    # old_string already qualified, so one numbered line is enough for new_string
    # (deleting all but one line of the pasted block is an ordinary edit).
    stripped_new = _strip_line_number_gutter(new_string, min_numbered=1)
    if stripped_new is None:
        if _GUTTER_LINE.search(new_string):
            _note_edit_match(None, "no_match")
            return content, 0, None, GUTTER_NEW_STRING_ERROR
        stripped_new = new_string
    if stripped_old == stripped_new:
        return content, 0, None, IDENTICAL_STRINGS_ERROR
    result = _run_strategy_chain(content, stripped_old, stripped_new, replace_all, strategies, keep_line_endings, path=path)
    if result and result[3] is None and correction_notes is not None:
        correction_notes.append(GUTTER_STRIPPED_NOTE)
    return result


def _note_edit_match(strategy: Optional[str], miss: Optional[str] = None) -> None:
    """Report to shared metrics which strategy landed (or why none did); a no-op unless a
    metered patch tool call is in progress."""
    try:
        from hermes_cli.observability.shared_metrics_harness import note_edit_match
    except Exception:
        return
    note_edit_match(strategy, miss)


# ── Escape-drift guards ──────────────────────────────────────────────────

def _detect_newline_literal_drift(content: str, matches: list[Span],
                                  old_string: str, new_string: str) -> Optional[str]:
    """Error string when a literal two-character ``\\n`` in the arguments stands in
    for a real line break in the file (arguments JSON-escaped one extra time), else None.

    Fires when some matched region contains a real newline and old_string holds MORE
    literal ``\\n`` than that region. old_string is copied from the file, so a genuine
    edit has equal counts even when the code legitimately contains ``"\\n"``; only the
    surplus is drift. Regions are compared one by one because joining them would
    multiply the file-side count under replace_all. new_string must carry a literal
    ``\\n`` too: that is what gets written in place of a line break, since
    _maybe_unescape_new_string deliberately never rewrites ``\\n``. ``\\r`` needs no
    guard here -- that helper converts it whenever old_string carries the same literal
    and the region has a real CR. Drift in
    new_string alone is indistinguishable from an edit that adds a ``\\n`` literal.
    """
    if "\\n" not in new_string:
        return None
    old_literals = old_string.count("\\n")
    for start, end in matches:
        region = content[start:end]
        if "\n" in region and old_literals > region.count("\\n"):
            return (
                "Escape-drift detected: old_string contains more literal "
                "'\\\\n' sequences than the matched region of the file, which "
                "has real line breaks there instead. This is almost always a "
                "tool-call serialization artifact where a line break got escaped "
                "one extra time; new_string would write it as backslash + n. "
                "Re-read the file with read_file and pass old_string/new_string "
                "with actual line breaks, keeping only the '\\\\n' sequences "
                "that appear literally in the file.")
    return None


# One or more \uXXXX codes in a row; an escaped backslash before the "u" makes it plain text.
_UNICODE_CODES_RE = re.compile(r"(?<!\\)(?:\\\\)*((?:\\u[0-9a-fA-F]{4})+)")


def _non_ascii_codes(text: str) -> dict[str, str]:
    """``{codes as written: the text they stand for}`` for every run of codes naming non-ASCII text."""
    found = {codes: json.loads(f'"{codes}"') for codes in _UNICODE_CODES_RE.findall(text)}
    return {codes: plain for codes, plain in found.items() if not plain.isascii()}


def _detect_unicode_code_drift(region: str, old_string: str, new_string: str) -> Optional[str]:
    """Error when old_string spells the region's real text as ``\\uXXXX`` codes and new_string would write
    such codes in its place. Codes the region really holds (JSON, source) are not drift."""
    if not _non_ascii_codes(new_string):
        return None
    for codes, plain in _non_ascii_codes(old_string).items():
        if (old_string.lower().count(codes.lower()) > region.lower().count(codes.lower())
                and any(char in region for char in plain if not char.isascii())):
            return (
                f"Escape-drift detected: old_string has the codes {codes} where the file has the real "
                f"text {plain}, so this edit would write codes from new_string into the file. Resend "
                f"old_string and new_string with the characters themselves instead of \\uXXXX codes.")
    return None


def _detect_escape_drift(content: str, matches: list[Span],
                         old_string: str, new_string: str) -> Optional[str]:
    """Error string when new_string carries tool-call escape artifacts, else None:
    ``\\'``/``\\"`` in both strings but not the matched region, doubled backslash
    runs, or a literal ``\\n`` standing in for a real line break."""
    has_quote_suspects = "\\'" in new_string or '\\"' in new_string
    if not has_quote_suspects and "\\" not in old_string:
        return None

    matched_regions = _matched_regions(content, matches)
    if has_quote_suspects:
        for suspect in ("\\'", '\\"'):
            if suspect in new_string and suspect in old_string and suspect not in matched_regions:
                plain = suspect[1]
                return (
                    f"Escape-drift detected: old_string and new_string contain "
                    f"the literal sequence {suspect!r} but the matched region of "
                    f"the file does not. This is almost always a tool-call "
                    f"serialization artifact where an apostrophe or quote got "
                    f"prefixed with a spurious backslash. Re-read the file with "
                    f"read_file and pass old_string/new_string without "
                    f"backslash-escaping {plain!r} characters.")
    if code_drift := _detect_unicode_code_drift(matched_regions, old_string, new_string):
        return code_drift
    newline_drift = _detect_newline_literal_drift(content, matches, old_string, new_string)
    if newline_drift:
        return newline_drift
    return _detect_backslash_doubling(matched_regions, old_string, new_string)


def _backslash_runs(s: str) -> list[int]:
    """Lengths of maximal backslash runs in ``s``, in order."""
    return [len(run) for run in re.findall(r"\\+", s)]


def _detect_backslash_doubling(matched_regions: str, old_string: str,
                               new_string: str) -> Optional[str]:
    """Detect old_string whose every backslash run is exactly 2x the file's (arguments
    JSON-escaped one extra time). Requires the same run count, a non-trivial signal
    (a run >= 2 or 2+ runs), and new_string not already matching the file's counts."""
    old_runs = _backslash_runs(old_string)
    file_runs = _backslash_runs(matched_regions)
    if (not old_runs or not file_runs or len(old_runs) != len(file_runs)
            or old_runs == file_runs
            or any(o != f * 2 for o, f in zip(old_runs, file_runs))
            or not (any(f >= 2 for f in file_runs) or len(file_runs) >= 2)
            or _backslash_runs(new_string) == file_runs):
        return None
    return (
        "Escape-drift detected: every backslash run in old_string is exactly "
        "twice as long as in the matched region of the file (e.g. the file "
        "has `\\\\` where old_string has `\\\\\\\\`). The tool-call arguments "
        "were JSON-escaped one extra time; applying new_string verbatim would "
        "double every backslash in the file. Re-read the file with read_file "
        "and resend old_string/new_string with the backslash counts exactly "
        "as they appear in the file.")


# (literal escape, control char, how old_string shows it typed the real char). A CR of a
# CRLF line ending is no evidence: a LF old_string matches CRLF lines, and a CR inside
# ``\r\n`` is the file's line ending, not text the model meant.
_UNESCAPABLE = (("\\t", "\t", re.compile("\t")), ("\\r", "\r", re.compile("\r(?!\n)")))


def _maybe_unescape_new_string(new_string: str, content: str, matches: list[Span],
                               old_string: str) -> str:
    """Convert literal ``\\t``/``\\r`` in new_string to control chars, per sequence, only when
    the matched region holds the real char AND old_string carries it (real, or as the same
    literal escape). Serialization drift hits both strings alike, so a region char old_string
    never mentioned -- a tab or CR the fuzzy match absorbed as wrap whitespace or a line
    ending -- leaves new_string's ``C:\\reports`` verbatim. ``sep = "\\t"`` files are left
    alone (no real tab in the region); ``\\n`` is excluded: it would mangle source literals."""
    if "\\t" not in new_string and "\\r" not in new_string:
        return new_string
    # An escaped CR immediately before a newline can be line-ending drift. A CRLF on disk
    # is not evidence for unescaping unrelated backslashes in Windows paths.
    if "\\r\n" in old_string and all("\\r\n" not in content[a:b] and "\r\n" in content[a:b] for a, b in matches):
        new_string = new_string.replace("\\r\n", "\r\n")
    for literal, control, typed in _UNESCAPABLE:
        # A trimmed span can stop between CR and LF. Allow lookahead but never count the next character.
        if (literal in new_string and any((hit := typed.search(content, start, end + 1)) and hit.start() < end
                                         for start, end in matches)
                and (literal in old_string or typed.search(old_string))):
            new_string = new_string.replace(literal, control)
    return new_string


# ── Replacement shaping ──────────────────────────────────────────────────

def _leading_whitespace(line: str) -> str:
    return line[:len(line) - len(line.lstrip(" \t"))]


def _first_meaningful_line(text: str) -> Optional[str]:
    return next((line for line in text.split("\n") if line.strip()), None)


def _match_starts_mid_line(content: str, start: int, end: int) -> bool:
    """Whether text outside the match precedes its first non-blank line.

    Leading newlines and blank lines do not make an anchor partial-line: the first
    code line can still be captured in full and need indentation adjustment.
    """
    first_line_start = start
    for line in content[start:end].split("\n"):
        if line.strip():
            line_start = content.rfind("\n", 0, first_line_start) + 1
            return bool(content[line_start:first_line_start].strip(" \t\r"))
        first_line_start += len(line) + 1
    return False


def _reindent_replacement(file_region: str, old_string: str, new_string: str, *,
                          match_starts_mid_line: bool) -> str:
    """Re-anchor ``new_string``'s indentation onto the file's actual base indent after a
    non-exact match: swap the LLM base prefix (first non-blank old_string line) for the
    file's, preserving relative nesting; shallower lines anchor to the file base.

    Preserve the supplied indentation when non-whitespace text precedes the match's
    first non-blank line: a partial-line expression has no reliable base indent.
    Leading line breaks and blank lines still allow whole-line re-anchoring.
    """
    if not new_string or match_starts_mid_line:
        return new_string
    old_first = _first_meaningful_line(old_string)
    file_first = _first_meaningful_line(file_region)
    if old_first is None or file_first is None:
        return new_string
    old_indent = _leading_whitespace(old_first)
    file_indent = _leading_whitespace(file_first)
    if old_indent == file_indent:
        return new_string

    out_lines: list[str] = []
    for line in new_string.split("\n"):
        if not line.strip():
            out_lines.append(line)
        elif _leading_whitespace(line).startswith(old_indent):
            out_lines.append(file_indent + line[len(old_indent):])
        else:
            out_lines.append(file_indent + line.lstrip(" \t"))
    return "\n".join(out_lines)


def _unicode_edit_plan(old_string: str, new_string: str) -> tuple[str, list]:
    """``(normalized old, old->new opcodes)``: independent of the file region, so
    a replace_all computes it once for every match."""
    norm_old = _unicode_normalize(old_string)
    return norm_old, SequenceMatcher(None, norm_old, new_string).get_opcodes()


def _preserve_unicode_in_replacement(file_region: str, new_string: str,
                                     plan: tuple[str, list]) -> str:
    """Apply only the old->new edits onto ``file_region``'s original (Unicode) text,
    so a unicode_normalized match doesn't flatten the file's em-dashes/smart quotes.
    ``plan`` is ``_unicode_edit_plan(old_string, new_string)``."""
    norm_old, opcodes = plan
    if norm_old != _unicode_normalize(file_region):
        return new_string  # strategy shouldn't have fired; fall back

    file_orig_to_norm = _build_orig_to_norm_map(file_region)

    result_parts: list[str] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            # The original char owning norm index i1, even one inside a multi-char expansion (em-dash -> '--').
            orig_start = bisect.bisect_right(file_orig_to_norm, i1) - 1
            orig_end = _norm_end_to_orig(file_orig_to_norm, orig_start, i2)
            result_parts.append(file_region[orig_start:orig_end])
        elif tag != "delete":
            result_parts.append(new_string[j1:j2])
    return "".join(result_parts)


# Strategies whose span is a run of whole lines, one per old_string line (the span of a line-wise
# comparison after trimming, tab/space collapsing or Unicode folding). The others (hard-wrap
# collapsing, literal-escape decoding) may split the text at different breaks.
_LINE_ALIGNED_STRATEGIES = frozenset({
    "line_trimmed", "whitespace_normalized", "indentation_flexible", "trimmed_boundary",
    "unicode_normalized", "block_anchor", "context_aware"})


def _keep_unchanged_lines(file_region: str, old_string: str, new_string: str, replacement: str) -> str:
    """``replacement`` with every line the edit leaves alone taken from ``file_region`` verbatim.

    The model retypes its context lines, so a line identical in old_string and new_string
    was not meant to change, but its retyped form differs from the file's (trailing spaces, tabs,
    smart quotes, dashes) and splicing the retyped form would silently rewrite it.
    ``replacement`` is ``new_string`` after re-indentation/Unicode shaping, so it has one line per
    ``new_string`` line; unchanged lines are swapped back for the file's own."""
    old_lines, new_lines = old_string.split("\n"), new_string.split("\n")
    file_lines, out = file_region.split("\n"), replacement.split("\n")
    if len(file_lines) != len(old_lines) or len(out) != len(new_lines):
        return replacement
    opcodes = SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes()
    matched = sum(i2 - i1 for tag, i1, i2, _j1, _j2 in opcodes if tag == "equal")
    in_place = sum(a == b for a, b in zip(old_lines, new_lines))
    if len(old_lines) == len(new_lines) and in_place >= matched:
        # Repeated lines let the matcher pair a kept line with a copy the edit replaced (a,a -> b,a
        # pairs the kept second ``a`` with the first). A line-for-line edit that leaves as many lines
        # in place is read by position instead.
        opcodes = [("equal", i, i + 1, i, i + 1) for i in range(len(old_lines)) if old_lines[i] == new_lines[i]]
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            # A CR is a line ending, not text: it stays exactly as the replacement already has it.
            out[j1:j2] = [kept.removesuffix("\r") + ("\r" if ours.endswith("\r") else "")
                          for kept, ours in zip(file_lines[i1:i2], out[j1:j2])]
    return "\n".join(out)


def _paired_row_edit(content: str, start: int, end: int, replacement: str,
                     pairs: list[Optional[int]]) -> tuple[int, int, str]:
    """Include the last row's terminator independently of where the first match starts."""
    taken = 2 if content.startswith("\r\n", end) else int(content.startswith("\n", end))
    if taken:
        end += taken
        if not pairs:
            # Pure deletion leaves at most the first row's prefix. Preserve its
            # own ending, not the ending of the last removed row.
            line_start = content.rfind("\n", 0, start) + 1
            if not content[line_start:start].strip(" \t"):
                return line_start, end, ""
            lf = content.index("\n", start, end)
            return start, end, "\r\n" if lf > start and content[lf - 1] == "\r" else "\n"
        replacement += "\n"
    return start, end, _with_local_line_endings(content, start, end, replacement, pairs)


def _apply_replacements(content: str, matches: list[Span],
                        new_string: str, old_string: Optional[str] = None,
                        unicode_plan: Optional[tuple[str, list]] = None,
                        keep_line_endings: KeepEndings = False,
                        whole_lines: bool = False,
                        keep_unchanged_lines: bool = False) -> str:
    """Splice ``new_string`` over each span (end-to-start so offsets stay valid);
    ``old_string`` non-None (non-exact match) re-indents it per region,
    ``unicode_plan`` (unicode_normalized match) keeps each region's typography,
    ``keep_unchanged_lines`` (line-aligned match) keeps the file's own text for lines old_string and
    new_string share, and
    ``keep_line_endings`` gives it the endings of the lines it replaces (a list is the
    explicit ``kept_lines`` pairing of ``fuzzy_find_and_replace``). ``whole_lines``: the
    search text ended its last line, so on an unterminated last line the edit is shaped as
    a whole line and its final break dropped, leaving the file without one as it was."""
    result = content
    right_start = len(content)
    for start, end in sorted(matches, key=lambda x: x[0], reverse=True):
        adjusted = new_string
        unterminated = whole_lines and end == len(content) and not content.endswith("\n")
        if old_string is not None:
            region = content[start:end] + ("\n" if unterminated else "")
            if unicode_plan is not None:
                # Each occurrence may use different typographic characters even
                # though all normalize to the same old_string.
                adjusted = _preserve_unicode_in_replacement(region, adjusted, unicode_plan)
            adjusted = _reindent_replacement(
                region, old_string, adjusted,
                match_starts_mid_line=_match_starts_mid_line(content, start, end),
            )
            if keep_unchanged_lines:
                adjusted = _keep_unchanged_lines(region, old_string, new_string, adjusted)
        if unterminated and adjusted.endswith("\n"):
            adjusted = adjusted[:-1].removesuffix("\r")
        if keep_line_endings is not False:
            # An LF at the start of a nonempty match owns the entire CRLF,
            # even when the replacement joins the two lines or deletes text.
            if end > start and start and content[start - 1:start + 1] == "\r\n":
                start -= 1
            # The match on the right may already own the CR at this end.
            # Never splice into its replacement or restore that CR here.
            if end > right_start:
                end = right_start
                # A retained trailing CR and the next replacement's leading
                # LF share one ending. The right side already restored it.
                if result.startswith("\r\n", end):
                    adjusted = adjusted.removesuffix("\r")
            if isinstance(keep_line_endings, list):
                start, end, adjusted = _paired_row_edit(content, start, end, adjusted, keep_line_endings)
            else:
                adjusted = _with_local_line_endings(content, start, end, adjusted)
            right_start = start
        result = result[:start] + adjusted + result[end:]
    return result


# ── "Did you mean?" diagnostics ──────────────────────────────────────────

def _visualize_whitespace(line: str) -> str:
    """Render the leading whitespace run visibly (→ = tab, · = space)."""
    stripped = line.lstrip(" \t")
    prefix = line[:len(line) - len(stripped)]
    return prefix.replace("\t", "→").replace(" ", "·") + stripped


def find_closest_lines(old_string: str, content: str, context_lines: int = 2, max_results: int = 3,
                       path: str = "") -> str:
    """Numbered snippets of the lines most similar to old_string's anchor line, or ''. The lines are found in
    the real text and shown as read_file shows ``path``; raises when their secrets cannot be hidden."""
    if not old_string or not content:
        return ""
    old_lines = old_string.splitlines()
    content_lines = content.splitlines()
    if not old_lines or not content_lines:
        return ""

    anchor = old_lines[0].strip() or next((l.strip() for l in old_lines if l.strip()), "")
    if not anchor:
        return ""

    scored = sorted(((SequenceMatcher(None, anchor, line.strip()).ratio(), i)
                     for i, line in enumerate(content_lines) if line.strip()), key=lambda x: -x[0])
    top = [s for s in scored if s[0] > 0.3][:max_results]
    if not top:
        return ""

    parts = []
    seen_ranges = set()
    shown = ShownLines(content_lines, path, content)
    for _, line_idx in top:
        start = max(0, line_idx - context_lines)
        end = min(len(content_lines), line_idx + len(old_lines) + context_lines)
        if (start, end) in seen_ranges:
            continue
        seen_ranges.add((start, end))
        parts.append("\n".join(
            f"{start + j + 1:4d}| {line}" for j, line in enumerate(shown.run(start, end))))
    result = "\n---\n".join(parts)

    # Whitespace-shaped miss: best line equals the anchor once stripped. Show
    # both with visible leading whitespace so the model copies the file's.
    best_line = content_lines[top[0][1]]
    if best_line.strip() == anchor and best_line != old_lines[0]:
        at = top[0][1]
        first = max(0, at - context_lines)
        file_line = shown.run(first, min(len(content_lines), at + len(old_lines) + context_lines))[at - first]
        sent = old_lines[0]
        if file_line != best_line:  # the same text but for its ends: what one hides, the other hides
            sent = sent[:len(sent) - len(sent.lstrip())] + file_line.strip()
        result += (
            "\n\nWhitespace difference detected (→ = tab, · = space):\n"
            f"  file has: {_visualize_whitespace(file_line)}\n"
            f"  you sent: {_visualize_whitespace(sent)}\n"
            "Use the exact whitespace shown in 'file has'.")
    return result


def format_no_match_hint(error: Optional[str], match_count: int,
                         old_string: str, content: str, path: str = "") -> str:
    """'\\n\\nDid you mean...' snippet for plain no-match errors only, else '' (ambiguous /
    escape-drift / identical errors also have ``match_count == 0`` but a hint would mislead)."""
    if match_count != 0 or not error or not error.startswith("Could not find"):
        return ""
    try:
        hint = find_closest_lines(old_string, content, path=path)
    except Exception:  # the plain error stays; a hint whose secrets could not be hidden is never shown
        logger.exception("patch: could not build the no-match hint")
        return ""
    return "\n\nDid you mean one of these sections?\n" + hint if hint else ""
